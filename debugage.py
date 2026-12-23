import torch, torch.nn as nn
from DCNet3D import DCNet3D  # à adapter

print(torch.__version__, torch.version.cuda)
c = torch.backends.cudnn
print(c.is_available(), c.enabled, c.version())

model = DCNet3D().cuda()
conv = model.enc1[0]
print(type(conv), conv)
print(conv.weight.shape, conv.weight.dtype, conv.weight.device)

def essai(nom, m, x):
    try:
        with torch.no_grad():
            y = m(x)
        print("OK   ", nom, tuple(y.shape))
    except Exception as e:
        print("ECHEC", nom, str(e).splitlines()[0])

for profondeur in (64, 512):
    x = torch.randn(1, 1, 64, 64, profondeur, device="cuda")
    essai(f"conv1 D={profondeur}", conv, x)
    essai(f"enc1  D={profondeur}", model.enc1, x)
    
    
