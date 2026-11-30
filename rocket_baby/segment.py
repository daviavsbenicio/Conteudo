import sys, numpy as np
from PIL import Image
from rembg import new_session, remove
S=sys.argv[1]
img=Image.open(f"{S}/assets/baby.png").convert("RGB")
sess=new_session("isnet-general-use")
m=remove(img, session=sess, only_mask=True)
m.save(f"{S}/assets/mask_raw.png")
a=np.array(m); print(a.shape, a.min(), a.max(), (a>128).mean())
# preview
prev=np.array(img).astype(float)
bg=np.zeros_like(prev); bg[...,1]=255
al=(a/255.)[...,None]
Image.fromarray((prev*al+bg*(1-al)).astype(np.uint8)).save(f"{S}/assets/seg_preview.png")
