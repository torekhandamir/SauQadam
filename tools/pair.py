"""Make a controlled camera pair and a frozen pan from CattleLameness N (11)."""
from pathlib import Path
import argparse
import subprocess
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("clip")
parser.add_argument("--ffmpeg", default="ffmpeg")
args = parser.parse_args()
out = Path(".local")
out.mkdir(exist_ok=True)
ffmpeg = [args.ffmpeg, "-loglevel", "error"]
raw = subprocess.check_output(ffmpeg + ["-i", args.clip, "-t", "4.6", "-vf",
    "fps=15,scale=640:360", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"])
frames = np.frombuffer(raw, np.uint8).reshape(-1, 360, 640, 3)

# The top strip in N11 contains only trees. Register it by phase correlation.
def translation(a, b):
    def spectrum(image):
        grey = image[:76].astype(float).mean(axis=2)
        return np.fft.rfft2((grey-grey.mean()) * np.hanning(76)[:, None])
    cross = spectrum(b) * spectrum(a).conj()
    corr = np.fft.irfft2(cross / np.maximum(abs(cross), 1e-8), s=(76,640), axes=(0,1))
    y,x = np.unravel_index(corr.argmax(), corr.shape)
    return [(x+320)%640-320, (y+38)%76-38]

motion = np.cumsum([[0,0]]+[translation(a,b) for a,b in zip(frames,frames[1:])],axis=0)
print('Background shift (px)',motion[::10].tolist())
assert abs(np.diff(motion,axis=0)).max()<48
width = int(np.ptp(motion[:,0])+640)
height = int(np.ptp(motion[:,1])+360)
width += width%2
height += height%2
offsets = motion.max(axis=0)-motion
def save(name, images, w,h):
    cmd=ffmpeg+["-f","rawvideo","-pix_fmt","rgb24","-s",f"{w}x{h}","-r","15","-i","-",
                "-an","-c:v","libx264","-crf","16","-pix_fmt","yuv420p","-y",str(out/(name+".mp4"))]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as p:
        for image in images:
            p.stdin.write(image.tobytes())
        p.stdin.close()
        if p.wait(): raise RuntimeError(name)

def place(frame,x,y):
    image=np.full((height,width,3),114,dtype=np.uint8)
    image[y:y+360,x:x+640]=frame
    return image

fixed=[place(frame,x,y) for frame,(x,y) in zip(frames,offsets)]
save("fixed",fixed,width,height)
# A smooth digital camera follows the stabilized walk, retaining the whole cow.
def follow():
    for i,image in enumerate(fixed):
        x,y=np.rint(np.mean(offsets[max(0,i-5):i+6],axis=0)).astype(int)
        yield image[y:y+360,x:x+640]
save("tracking",follow(),640,360)
save("pan",(place(frames[0],x,y) for x,y in offsets),width,height)
