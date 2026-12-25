parts={'Qwen1.zip': '32a82e8c7adde16fa3b90fd65968689666a81310228d8202da2a0b2df24f2238', 'Qwen2.zip': '6838522091f4864ba1aa5f66ddcec112843f69d4098c0b903940a2fd776aa4a4', 'Qwen3.zip': '356963ad4bb284d5ba993511da0727e0c9cdeea81fe8e1de4efc9b8fdceb6cd7', 'Qwen4.zip': '86b55b23b2007a55d9176c52d88e678653a88dc61e0d2135b58ca1d189179024', 'Qwen5.zip': 'd8e17b5e2782ee879b55c55ef66734c5bac6ae7e483697696534e906985f8990', 'Qwen6.zip': '62a764a7d276f394201cdd8cddab58cd312d4b3065d7d3693059b20355d7f26e'}
from pathlib import Path
from zipfile import ZipFile
from tempfile import TemporaryFile
import hashlib
base=Path(__file__).resolve().parent
with TemporaryFile() as out:
    for filename, expected in parts.items():
        path=base/filename
        if not path.exists():
            raise SystemExit(f"Place {filename} in {base} and try again.")
        with ZipFile(path) as source:
            data=source.read("chunk")
        if hashlib.sha256(data).hexdigest()!=expected:
            raise SystemExit(f"Download {filename} again.")
        out.write(data)
    with ZipFile(out) as model:
        for entry in model.infolist():
            entry.filename=entry.filename.removeprefix("VehicleGPT_Final/")
            model.extract(entry,base)
print("Installed Qwen in",base/"edge_model")
