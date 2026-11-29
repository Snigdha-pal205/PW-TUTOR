"""Checks that invalid lessons cannot be published as finished videos."""

import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch
from contextlib import nullcontext

from PIL import Image
import annotate
from lesson_timeline import BoardTimeline
from quality_gate import inspect_render,validate_science,write_review
from lesson_audit import audit_lesson


def distance_lesson():
    actions=[
        {"id":"x","op":"arrow","points":[[80,400],[420,400]]},
        {"id":"y","op":"arrow","points":[[100,420],[100,80]]},
        {"id":"a","op":"ellipse","points":[[137,317],[143,323]]},
        {"id":"b","op":"ellipse","points":[[257,157],[263,163]]},
        {"id":"la","op":"label","points":[[110,340]],"text":"A (1, 2)"},
        {"id":"lb","op":"label","points":[[280,150]],"text":"B (4, 6)"},
        {"id":"answer","op":"write","text":"d = 5 units"}]
    return {"actions":actions},{"profile":"coordinate_distance_2d","objects":{
        "x_axis":"x","y_axis":"y","point_a":"a","point_b":"b","answer":"answer"}}


def mirror_lesson():
    hit=(300+(200**2-5**2)**.5,255)
    actions=[{"id":name,"op":"label","points":[point],"text":name} for name,point in
             (("p",[500,250]),("f",[400,250]),("c",[300,250]))]
    actions += [
        {"id":"axis","op":"stroke","points":[[250,250],[550,250]]},
        {"id":"mirror","op":"stroke","points":[[499,230],[500,250],[499,270]]},
        {"id":"object","op":"arrow","points":[[300,250],[300,260]]},
        {"id":"image","op":"arrow","points":[[300,250],[300,240]]},
        {"id":"i1","op":"stroke","points":[[300,260],[500,250]]},
        {"id":"r1","op":"stroke","points":[[500,250],[300,240]]},
        {"id":"i2","op":"stroke","points":[[300,260],list(hit)]},
        {"id":"r2","op":"stroke","points":[list(hit),[300,240]]},
        {"id":"answer","op":"write","text":"dmin = 0"}]
    return {"actions":actions},{"profile":"concave_mirror_minimum_separation","objects":{
        "pole":"p","focus":"f","centre":"c","axis":"axis","mirror":"mirror",
        "object":"object","image":"image","answer":"answer"},
        "rays":[{"incident":"i1","reflected":"r1"},{"incident":"i2","reflected":"r2"}]}


class ScienceTests(unittest.TestCase):
    def test_supported_distance_uses_question_and_plot(self):
        plan,contract=distance_lesson()
        question="Find the distance between (1, 2) and (4, 6)."
        self.assertEqual(validate_science(plan,question,contract),[])
        plan["actions"][-1]["text"]="d = 4 units"
        self.assertTrue(validate_science(plan,question,contract))

    def test_correct_answer_does_not_hide_a_wrong_plot(self):
        plan,contract=distance_lesson()
        plan["actions"][3]["points"]=[[257,237],[263,243]]
        self.assertTrue(validate_science(plan,"Distance between (1,2) and (4,6)",contract))

    def test_correct_final_answer_does_not_hide_false_intermediate_work(self):
        plan,contract=distance_lesson()
        plan["actions"].append({"id":"bad_work","op":"write","text":"3² + 4² = 24"})
        self.assertIn("EQUATION_NOT_VERIFIED",[p["code"] for p in validate_science(plan,"Distance between (1,2) and (4,6)",contract)])

    def test_radical_work_and_unknown_calls_are_checked_without_execution(self):
        plan,contract=distance_lesson()
        plan["actions"].append({"id":"work","op":"write","text":"d = √[(x₂-x₁)²+(y₂-y₁)²] = 5 units"})
        self.assertEqual(validate_science(plan,"Distance between (1,2) and (4,6)",contract),[])
        plan["actions"][-1]["text"]="d = __import__('os').system('never run')"
        self.assertTrue(validate_science(plan,"Distance between (1,2) and (4,6)",contract))

    def test_unsupported_and_malformed_contracts_need_review(self):
        plan,contract=distance_lesson()
        self.assertTrue(validate_science(plan,"Any question",{"profile":"solenoid"}))
        contract["objects"]=[]
        self.assertTrue(validate_science(plan,"Any question",contract))

    def test_mirror_law_and_ray_directions(self):
        plan,contract=mirror_lesson()
        question="For a concave mirror, find the minimum distance between a real object and its real image."
        self.assertEqual(validate_science(plan,question,contract),[])
        next(a for a in plan["actions"] if a["id"]=="r2")["points"].reverse()
        self.assertTrue(validate_science(plan,question,contract))

    def test_duplicate_ray_pair_does_not_count_as_two_rays(self):
        plan,contract=mirror_lesson();contract["rays"][1]=dict(contract["rays"][0])
        self.assertTrue(validate_science(plan,"Concave minimum distance real object real image",contract))

    def test_a_good_case_cannot_hide_an_unverified_second_diagram(self):
        plan,contract=mirror_lesson()
        plan["actions"].append({"id":"other_case","op":"arrow","points":[[100,100],[100,200]]})
        issues=validate_science(plan,"Concave minimum distance real object real image",contract)
        self.assertIn("UNVERIFIED_GEOMETRY",[p["code"] for p in issues])


class RenderAndPublicationTests(unittest.TestCase):
    def board(self, rows):
        return SimpleNamespace(background=Image.new("RGB",(1280,720),"white"),written_regions=rows,
            rendered_marks={},rendered_paths={},reference_pointers=[{}],reading_lasers=[],
            frame=lambda at:Image.new("RGB",(1280,720),"white"))

    def row(self,text,size=24):
        return {"text":text,"size":size,"x":100,"y":100,"positions":[0,160],"start":0,"until":None}

    def test_raw_notation_and_tiny_text_are_blockers(self):
        board=self.board({1:[self.row(r"v=2fRightarrow d=0",12)]})
        codes=[p["code"] for p in inspect_render(board,{},BoardTimeline([],[]),[],10)]
        self.assertIn("RAW_NOTATION",codes);self.assertIn("SMALL_TEXT",codes)

    def test_real_text_collisions_are_detected_but_shared_alias_is_not(self):
        a=[self.row("A")];b=[self.row("B")]
        board=self.board({1:a,2:b})
        self.assertIn("TEXT_OVERLAP",[p["code"] for p in inspect_render(board,{},BoardTimeline([],[]),[],10)])
        board.written_regions[2]=a
        self.assertNotIn("TEXT_OVERLAP",[p["code"] for p in inspect_render(board,{},BoardTimeline([],[]),[],10)])

    def test_a_brief_laser_dot_cannot_certify_continuous_references(self):
        board=self.board({})
        board.reference_pointers=[{"start":5,"end":5.2}]
        board.reading_lasers=[(0,0,20,0,.2,False,False)]
        transcript=[{"offsets":{"from":0,"to":5000}}]
        codes=[p["code"] for p in inspect_render(board,{"reading_end":1},BoardTimeline([],[]),transcript,10)]
        self.assertIn("LASER_GAPS",codes)
        self.assertIn("READING_LASER_GAPS",codes)

    def test_review_persists_without_creating_or_overwriting_video(self):
        with tempfile.TemporaryDirectory() as folder:
            output=Path(folder)/"lesson.mp4";output.write_bytes(b"previous good video")
            report,page=write_review(output,self.board({}),BoardTimeline([],[]),[],10,
                [{"code":"BAD","message":"<script>unsafe</script>","objects":[]}],{})
            self.assertEqual(report["status"],"needs_review")
            self.assertEqual(output.read_bytes(),b"previous good video")
            self.assertIn("&lt;script&gt;",page.read_text())

    def test_cli_exports_available_content_without_quality_gate(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);image=root/"question.png";Image.new("RGB",(1280,720),"white").save(image)
            audio=root/"audio.wav";audio.write_bytes(b"input")
            model=root/"model.bin";model.write_bytes(b"weights")
            output=root/"lesson.mp4";output.write_bytes(b"old final")
            speech={"transcription":[{"text":"A real explanation.","tokens":[],"offsets":{"from":0,"to":10000}}]}
            plan={"actions":[{"id":"note","op":"write","text":"d=5","chunk":1}],"review_issues":[]}
            timeline=BoardTimeline([(0,1,plan["actions"][0])],[])
            def cached(stage,key):
                return [] if stage=="ocr" else {"document":speech} if stage=="speech" else None
            with patch("sys.argv",["annotate.py",str(image),str(audio),str(output),"--model",str(model),"--planner","nvidia"]),\
                 patch.dict("os.environ",{"NVIDIA_API_KEY":"test-key"}),\
                 patch.object(annotate,"generation_lock",return_value=nullcontext()),\
                 patch.object(annotate.pipeline_cache,"read",side_effect=cached),\
                 patch.object(annotate,"run",return_value=SimpleNamespace(stdout="10")),\
                 patch.object(annotate,"NvidiaPlanner"),\
                 patch.object(annotate,"direct_nvidia_lesson",return_value=(plan,timeline)),\
                 patch.object(annotate.semantic,"render_plan"),\
                 patch.object(annotate,"render") as encoder:
                annotate.main()
                encoder.assert_called_once()
            self.assertEqual(output.read_bytes(),b"old final")
            self.assertFalse(output.with_name("lesson-review.json").exists())

    def test_cli_does_not_require_scientific_review_for_export(self):
        for correct,verdict,planning_issues in ((True,"pass",[]),(False,"pass",[]),
                                               (True,"needs_review",[]),(True,"pass",["Missing supporting construction."])):
            with self.subTest(correct=correct,verdict=verdict,planning_issues=planning_issues),tempfile.TemporaryDirectory() as folder:
                root=Path(folder);image=root/"q.png";Image.new("RGB",(1280,720),"white").save(image)
                audio=root/"a.wav";audio.write_bytes(b"input");model=root/"model.bin";model.write_bytes(b"weights")
                output=root/"lesson.mp4";plan,contract=distance_lesson();plan["review_issues"]=planning_issues
                if not correct:plan["actions"][-1]["text"]="d = 4 units"
                speech={"transcription":[{"text":"Find the distance.","tokens":[],"offsets":{"from":0,"to":10000}}]}
                line={"text":"Find the distance between (1,2) and (4,6)","box":{"x0":0,"y0":0,"x1":500,"y1":30},"words":[]}
                def cached(stage,key):return [line] if stage=="ocr" else {"document":speech} if stage=="speech" else None
                with patch("sys.argv",["annotate.py",str(image),str(audio),str(output),"--model",str(model),"--planner","nvidia"]),\
                     patch.dict("os.environ",{"NVIDIA_API_KEY":"test-key"}),\
                     patch.object(annotate,"generation_lock",return_value=nullcontext()),\
                     patch.object(annotate.pipeline_cache,"read",side_effect=cached),\
                     patch.object(annotate,"run",return_value=SimpleNamespace(stdout="10")),\
                     patch.object(annotate,"NvidiaPlanner"),\
                     patch.object(annotate,"direct_nvidia_lesson",return_value=(plan,BoardTimeline([],[]))),\
                     patch.object(annotate.semantic,"render_plan"),\
                     patch("lesson_audit.audit_lesson") as audit,\
                     patch.object(annotate,"render") as encoder:
                    annotate.main()
                    encoder.assert_called_once()
                    audit.assert_not_called()
                    self.assertFalse(output.with_name("lesson-review.html").exists())

    def test_unavailable_scientific_review_fails_closed(self):
        def unavailable(*args,**kwargs):raise RuntimeError("Reviewer unavailable")
        with patch("lesson_audit.evidence_text",return_value="question"),patch("lesson_audit.pipeline_cache.read",return_value=None):
            result=audit_lesson(unavailable,Path('unused.png'),[],[],{"actions":[]},None,Path('/tmp'))
        self.assertEqual(result["verdict"],"needs_review")

    def test_studio_publishes_generated_video_without_review_gate(self):
        from app import Studio
        with tempfile.TemporaryDirectory() as folder:
            output=Path(folder)/'lesson.mp4';output.write_bytes(b'completed output')
            process=MagicMock()
            process.__enter__.return_value=process
            process.stdout=iter(['[4/4] Rendering and muxing the original narration'])
            process.wait.return_value=0
            studio=Studio()
            with patch('app.subprocess.Popen',return_value=process), patch('app.verify_key'), patch('app.describe_media',return_value={'format':'MP4'}):
                studio.run(Path('slide.png'),Path('audio.mp3'),output,Path('model.bin'),'test-key')
            state=studio.snapshot()
            self.assertFalse(state['running'])
            self.assertEqual(state['progress'],100)
            self.assertEqual(state['output']['name'],'lesson.mp4')
            self.assertIsNone(state['error'])


if __name__=="__main__":
    unittest.main()
