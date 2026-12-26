"""Basic clean-install tests with no private inputs. Run after fetching both exports."""
from PIL import Image
from app import predict, HASH, Path
import local_cpu

root = Path(__file__).resolve().parent/"models"
for crop in HASH:
    photo = Image.new('RGB',(160,90),(37,98,61))
    a = predict(photo,crop,root)
    b = local_cpu.predict(photo,crop)
    assert a[0] == b[0] and abs(a[1]-b[1]) < .002
    assert len(a[2]) == 3 and a[3].size==(128,128)
    print(crop,'OK')
for image,crop in [(None,"paddy"),(photo,"other"),(Image.new("RGB",(16,16)),"mango")]:
    try:
        predict(image,crop,root)
    except ValueError:
        continue
    raise AssertionError("Invalid input accepted")
print("Smoke tests complete")

