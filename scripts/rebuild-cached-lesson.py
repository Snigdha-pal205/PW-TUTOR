"""Re-render a saved SVG lesson with current layout, retaining its written plan.

Requires the original media, matching Whisper model and existing OCR/speech caches.
No hosted model request is made. Writes a new MP4 rather than replacing the source.
"""
import argparse
import json
from pathlib import Path
import sys
import tempfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PIL import Image,ImageOps
from annotate import ROOT,FONT,Board,Narration,run,render,FINAL_BOARD_HOLD,generation_lock
import pipeline_cache
import semantic
from scene_geometry import resolve_scene


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('report','slide','audio','output'):parser.add_argument(name,type=Path)
    parser.add_argument('--model',type=Path,default=ROOT/'.models/ggml-small.bin')
    args=parser.parse_args()
    if args.output.resolve() in (args.report.resolve(),args.slide.resolve(),args.audio.resolve()):parser.error('Choose a new output filename.')
    report=json.loads(args.report.read_text());plan=report['plan']
    with tempfile.TemporaryDirectory() as folder:
        work=Path(folder)
        with Image.open(args.slide) as source:
            image=ImageOps.contain(source.convert('RGB'),(1280,720),Image.Resampling.LANCZOS)
        background=Image.new('RGB',(1280,720),'white');background.paste(image,((1280-image.width)//2,(720-image.height)//2))
        normalized=work/'slide.png';background.save(normalized)
        lines=pipeline_cache.read('ocr',pipeline_cache.key_for('ocr-v2',pipeline_cache.file_digest(normalized)))
        stat=args.model.stat()
        speech=pipeline_cache.read('speech',pipeline_cache.key_for('speech-v7',pipeline_cache.file_digest(args.audio),str(args.model.resolve()),stat.st_size,stat.st_mtime_ns,False,False))
        if lines is None or not speech:parser.error('Matching OCR and speech caches are required. Generate once with the original inputs first.')
        replacements={}
        for action in plan['actions']:
            if action.get('op')!='svg' or not action.get('svg_file'):continue
            cached=json.loads(Path(action['svg_file']).with_suffix('.json').read_text())
            geometry,issues=resolve_scene([{'id':action['id'],'op':'svg','svg':cached['source_svg'],'objects':cached['objects']}])
            if issues:raise ValueError(issues)
            replacements.update(geometry)
        plan['actions']=[{**a,**replacements[a['id']]} if a.get('svg_component') and a['id'] in replacements else a for a in plan['actions']]
        doc=speech['document'];transcript=doc['transcription'];narration=Narration(doc)
        duration=float(run('ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',str(args.audio),capture_output=True,text=True).stdout)
        board=Board(background,str(FONT),pen=True)
        timeline=semantic.compile_board_timeline(board,lines,plan,transcript,narration,duration)
        semantic.render_plan(board,lines,plan,transcript,narration,duration,timeline=timeline)
        args.output.parent.mkdir(parents=True,exist_ok=True)
        board.frame(max(0,duration-.1)).save(args.output.with_suffix('.png'))
        with generation_lock(ROOT/'.models/generation.lock'):
            render(board,args.audio,args.output,duration,work/'video.mp4',threads=2,hold=FINAL_BOARD_HOLD)
        report['plan']=plan;report['issues']=timeline.issues
        args.output.with_suffix('.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
        print(f'Saved {args.output}')

if __name__=='__main__':main()
