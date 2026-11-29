"""Regression coverage for unrestricted contours and static teaching targets."""
import unittest
from PIL import Image
from annotate import Board, FONT, Narration
from nvidia_lesson import compile_lesson
from scene_geometry import resolve_scene
from svg_diagram import compile_svg
import semantic


class SvgDiagramTests(unittest.TestCase):
    def spec(self, body):
        return {'id':'picture','op':'svg','svg':f'<svg viewBox="0 0 1000 500">{body}</svg>',
                'objects':[{'id':'shape','purpose':'the actual object being explained'}]}

    def test_freeform_curve_survives_compilation_and_is_visible_at_frame_zero(self):
        spec=self.spec('<path id="shape" d="M500 40 C450 135 350 220 350 310 A150 150 0 0 0 650 310 C650 220 550 135 500 40 Z" fill="#b9e6f2" stroke="#20395a" stroke-width="4"/>')
        geometry,issues=resolve_scene([spec])
        self.assertEqual(issues,[])
        transcript=[{'text':'Look at the shape.','offsets':{'from':0,'to':5000},'tokens':[]}]
        plan=compile_lesson({'actions':[]},transcript,list(geometry.values()))
        board=Board(Image.new('RGB',(1280,720),'white'),str(FONT))
        semantic.render_plan(board,[],plan,transcript,Narration({'transcription':transcript}),5)
        self.assertEqual(len(board.rendered_marks),2)
        self.assertTrue(board.marks)
        self.assertEqual(board.marks[0][2:4],(0,0))
        self.assertTrue(all(a['op']!='write' for a in plan['actions']))
        target=geometry['picture-shape']
        self.assertTrue(target['svg_target'])
        self.assertEqual(resolve_scene(list(geometry.values()))[1],[])
        board.frame(0).save('output/svg-contour-on-slide-check.png')

    def test_open_strokes_do_not_create_black_filled_polygons(self):
        from svg_diagram import sanitize_svg
        root=sanitize_svg('<svg><g stroke="blue"><path d="M100 100 H800 V400"/><polyline points="100,100 800,100 800,400"/></g><path d="M20 20 L80 20 L50 80 Z" fill="red"/></svg>')
        self.assertEqual(root.find('g/path').get('fill'),'none')
        self.assertEqual(root.find('g/polyline').get('fill'),'none')
        self.assertEqual(root.find('path').get('fill'),'red')
        root=sanitize_svg('<svg fill="orange"><path stroke="blue" d="M0 0 L80 80 L80 0"/></svg>')
        self.assertIsNone(root.find('path').get('fill'))

    def test_target_is_measured_from_transformed_visible_geometry(self):
        data,_=compile_svg(self.spec('<g transform="translate(100 50)"><path id="shape" d="M20 20 L220 20 L120 180 Z" fill="#20395a"/></g>'))
        target=data['targets'][0]
        self.assertGreaterEqual(target['bounds'][0],119)
        self.assertLessEqual(target['bounds'][2],321)
        self.assertGreater(target['focus'][1],70)

    def test_oversized_contours_fit_and_missing_targets_are_reported(self):
        data,_=compile_svg(self.spec('<path id="shape" d="M10 10 L1400 700" stroke="red"/>'))
        left,top,right,bottom=data['full']['bounds']
        self.assertTrue(0<=left<right<=1000 and 0<=top<bottom<=500)
        with self.assertRaisesRegex(ValueError,'missing'):
            compile_svg(self.spec('<circle id="other" cx="400" cy="200" r="50"/>'))

    def test_function_graph_computes_roots_and_ticks_without_bezier_guessing(self):
        spec=self.spec('<g id="shape" data-function="12*t - 3*t**2" data-variable="t" data-domain="0 5" data-x-label="t (s)" data-y-label="v (m/s)"/>')
        data,path=compile_svg(spec)
        descriptions=[o['purpose'] for o in data['objects']]
        self.assertTrue(any('t = 4' in text for text in descriptions))
        self.assertTrue(any('t = 0' in text for text in descriptions))
        self.assertTrue(any('Computed curve' in text for text in descriptions))
        self.assertGreater(path.stat().st_size,1000)
        from function_graph import expression
        f=expression('sin(x) + x**2','x')
        self.assertAlmostEqual(f(2),4.9092974268)
        with self.assertRaises(ValueError):expression('__import__("os").getcwd()','x')(1)

    def test_svg_arrowheads_follow_the_vector_instead_of_pointing_sideways(self):
        spec=self.spec('<defs><marker id="head" markerWidth="14" markerHeight="14" refX="12" refY="7" orient="auto-start-reverse"><path d="M0 0 L12 7 L0 14 Z" fill="#20395a"/></marker></defs><line id="shape" x1="500" y1="100" x2="500" y2="400" stroke="#20395a" stroke-width="5" marker-end="url(#head)"/>')
        data,_=compile_svg(spec)
        left,top,right,bottom=data['full']['bounds']
        self.assertLess(right-left,35)
        self.assertLessEqual(bottom,403)

    def test_existing_result_is_not_appended_twice_after_its_unit(self):
        transcript=[{'text':'The time is four seconds.','offsets':{'from':0,'to':5000},'tokens':[{'text':' The time is four seconds.','offsets':{'from':0,'to':5000}}]}]
        plan=compile_lesson({'actions':[{'id':'answer','op':'write','chunk':1,'word':1,'end_chunk':1,'text':'t = 4 s','result_text':'4','result_chunk':1}]},transcript)
        action=plan['actions'][0]
        self.assertEqual(action['text'],'t =')
        self.assertEqual(action['result_text'],'4 s')

    def test_label_is_moved_off_a_line_without_changing_the_line(self):
        spec={'id':'diagram','op':'svg','svg':'<svg viewBox="0 0 1000 500"><line id="edge" x1="80" y1="250" x2="920" y2="250" stroke="#20395a" stroke-width="4"/><text id="label" x="400" y="260" font-size="32">Distance</text></svg>','objects':[{'id':'edge','purpose':'edge'},{'id':'label','purpose':'distance label'}]}
        data,_=compile_svg(spec)
        box=next(t['bounds'] for t in data['targets'] if t['id']=='label')
        self.assertTrue(box[3]<=244 or box[1]>=256)
        self.assertEqual(data['label_issues'],[])
        import xml.etree.ElementTree as ET
        line=next(n for n in ET.fromstring(data['svg']).iter() if n.get('id')=='edge')
        self.assertEqual((line.get('x1'),line.get('y1'),line.get('x2'),line.get('y2')),('80','250','920','250'))

    def test_transformed_label_clearance_is_measured_in_final_coordinates(self):
        spec={'id':'diagram','op':'svg','svg':'<svg viewBox="0 0 1000 500"><g transform="translate(50 30) scale(.8 1.2)"><line id="edge" x1="100" y1="150" x2="800" y2="150" stroke="#20395a" stroke-width="4"/><text id="label" x="200" y="160" font-size="32">Label</text></g></svg>','objects':[{'id':'label','purpose':'label'}]}
        data,_=compile_svg(spec);box=data['targets'][0]['bounds']
        self.assertTrue(box[3]<=204 or box[1]>=216)
        self.assertEqual(data['label_issues'],[])

    def test_two_labels_are_not_placed_on_each_other(self):
        spec={'id':'diagram','op':'svg','svg':'<svg viewBox="0 0 1000 500"><text id="a" x="400" y="200" font-size="32">First label</text><text id="b" x="400" y="200" font-size="32">Second label</text></svg>','objects':[{'id':'a','purpose':'first'},{'id':'b','purpose':'second'}]}
        data,_=compile_svg(spec);a,b=[t['bounds'] for t in data['targets']]
        self.assertTrue(a[2]<b[0] or b[2]<a[0] or a[3]<b[1] or b[3]<a[1])
        self.assertEqual(data['label_issues'],[])

    def test_result_at_the_same_verified_cue_is_kept_in_the_written_row(self):
        transcript=[{'text':'The answer is five units.','offsets':{'from':1000,'to':4000},'tokens':[{'text':' The answer is five units.','offsets':{'from':1000,'to':4000}}]}]
        narration=Narration({'transcription':transcript})
        plan={'actions':[{'id':'answer','op':'write','chunk':1,'word':1,'end_chunk':1,'text':'d = √25 =','result_text':'5 units','result_chunk':1,'result_word':1}], 'beats':[],'phrase_timing':True,'teaching_flow':True}
        actions=semantic.normalize_actions(plan,transcript,narration,5)
        self.assertIn('5 units',actions[0][2]['text'])
        self.assertFalse(actions[0][2].get('result_text'))

    def test_external_resources_are_not_loaded(self):
        with self.assertRaises(ValueError):
            compile_svg(self.spec('<image id="shape" href="https://example.com/image.png"/>'))


if __name__=='__main__':unittest.main()
