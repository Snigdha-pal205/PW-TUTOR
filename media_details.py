"""Small, best-effort descriptors for locally selected and generated media."""
import json
import math
from pathlib import Path
import subprocess
from PIL import Image


def describe_media(path):
    path=Path(path)
    details={'size_bytes':path.stat().st_size,'format':path.suffix.lstrip('.').upper()}
    if path.suffix.lower() in ('.png','.jpg','.jpeg','.webp'):
        try:
            with Image.open(path) as image:
                width,height=image.size
                if image.getexif().get(274) in (5,6,7,8):width,height=height,width
                details.update(width=width,height=height)
        except (OSError,ValueError):pass
        return details
    try:
        response=subprocess.run(['ffprobe','-v','error','-show_entries','format=duration:stream=codec_type,width,height,duration','-of','json',str(path)],capture_output=True,text=True,timeout=8,check=True)
        document=json.loads(response.stdout)
        durations=[document.get('format',{}).get('duration')]
        for stream in document.get('streams',[]):
            durations.append(stream.get('duration'))
            if stream.get('codec_type')=='video' and stream.get('width') and stream.get('height'):
                details.update(width=stream['width'],height=stream['height'])
        values=[]
        for value in durations:
            try:value=float(value)
            except (TypeError,ValueError):continue
            if math.isfinite(value) and value>=0:values.append(value)
        if values:details['duration_seconds']=max(values)
    except (OSError,subprocess.SubprocessError,ValueError):pass
    return details
