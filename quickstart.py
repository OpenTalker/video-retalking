"""Local, single-job demo. The full inference CLI remains available."""
from pathlib import Path
import hashlib
import shutil
import subprocess
import sys
import tempfile
import uuid
import zipfile

import gradio as gr

ASSETS = [
    ('checkpoints/detection_Resnet50_Final.pth', 109497761, 'https://github.com/xinntao/facexlib/releases/download/v0.1.0/detection_Resnet50_Final.pth'),
    ('checkpoints/parsing_parsenet.pth', 85331193, 'https://github.com/xinntao/facexlib/releases/download/v0.2.2/parsing_parsenet.pth'),
    ('.torch/hub/checkpoints/2DFAN4-cd938726ad.zip', 96316515, 'https://www.adrianbulat.com/downloads/python-fan/2DFAN4-cd938726ad.zip'),
    ('.torch/hub/checkpoints/s3fd-619a316812.pth', 89843225, 'https://www.adrianbulat.com/downloads/python-fan/s3fd-619a316812.pth'),
    ('checkpoints/30_net_gen.pth', 33877439, 'https://github.com/OpenTalker/video-retalking/releases/download/v0.0.1/30_net_gen.pth'),
    ('checkpoints/BFM.zip', 404749663, 'https://github.com/OpenTalker/video-retalking/releases/download/v0.0.1/BFM.zip'),
    ('checkpoints/DNet.pt', 180424655, 'https://github.com/OpenTalker/video-retalking/releases/download/v0.0.1/DNet.pt'),
    ('checkpoints/ENet.pth', 573261168, 'https://github.com/OpenTalker/video-retalking/releases/download/v0.0.1/ENet.pth'),
    ('checkpoints/expression.mat', 1456, 'https://github.com/OpenTalker/video-retalking/releases/download/v0.0.1/expression.mat'),
    ('checkpoints/face3d_pretrain_epoch_20.pth', 288860037, 'https://github.com/OpenTalker/video-retalking/releases/download/v0.0.1/face3d_pretrain_epoch_20.pth'),
    ('checkpoints/GFPGANv1.3.pth', 348632874, 'https://github.com/OpenTalker/video-retalking/releases/download/v0.0.1/GFPGANv1.3.pth'),
    ('checkpoints/GPEN-BFR-512.pth', 284085738, 'https://github.com/OpenTalker/video-retalking/releases/download/v0.0.1/GPEN-BFR-512.pth'),
    ('checkpoints/LNet.pth', 1534697728, 'https://github.com/OpenTalker/video-retalking/releases/download/v0.0.1/LNet.pth'),
    ('checkpoints/ParseNet-latest.pth', 85331193, 'https://github.com/OpenTalker/video-retalking/releases/download/v0.0.1/ParseNet-latest.pth'),
    ('checkpoints/RetinaFace-R50.pth', 109497761, 'https://github.com/OpenTalker/video-retalking/releases/download/v0.0.1/RetinaFace-R50.pth'),
    ('checkpoints/shape_predictor_68_face_landmarks.dat', 99693937, 'https://github.com/OpenTalker/video-retalking/releases/download/v0.0.1/shape_predictor_68_face_landmarks.dat'),
]


# SHA-256 of the reference files used for the bundled demo.
SHA256 = {
    "checkpoints/detection_Resnet50_Final.pth": "6d1de9c2944f2ccddca5f5e010ea5ae64a39845a86311af6fdf30841b0a5a16d",
    "checkpoints/parsing_parsenet.pth": "3d558d8d0e42c20224f13cf5a29c79eba2d59913419f945545d8cf7b72920de2",
    ".torch/hub/checkpoints/2DFAN4-cd938726ad.zip": "cd938726adb1f15f361263cce2db9cb820c42585fa8796ec72ce19107f369a46",
    ".torch/hub/checkpoints/s3fd-619a316812.pth": "619a31681264d3f7f7fc7a16a42cbbe8b23f31a256f75a366e5a1bcd59b33543",
    "checkpoints/30_net_gen.pth": "4db83e1727128e2c5de27bc80d2929586535e04a709af45016a63e7cf7c46b0c",
    "checkpoints/BFM.zip": "369eb3177ca5491fe04c2a9aba2d33a39642681f57796fbc611dab36f9a10656",
    "checkpoints/DNet.pt": "41220d2973c0ba2eab6e8f17ed00711aef5a0d76d19808f885dc0e3251df2e80",
    "checkpoints/ENet.pth": "967ee3ed857619cedd92b6407dc8a124cbfe763cc11cad58316fe21271a8928f",
    "checkpoints/expression.mat": "93e9d69eb46e866ed5cbb569ed2bdb3813254720fb0cb745d5b56181faf9aec5",
    "checkpoints/face3d_pretrain_epoch_20.pth": "6d17a6b23457b521801baae583cb6a58f7238fe6721fc3d65d76407460e9149b",
    "checkpoints/GFPGANv1.3.pth": "c953a88f2727c85c3d9ae72e2bd4846bbaf59fe6972ad94130e23e7017524a70",
    "checkpoints/GPEN-BFR-512.pth": "f1002c41add95b0decad69604d80455576f7187dd99ca16bd611bcfd44c10b51",
    "checkpoints/LNet.pth": "7ae06fef0454c421b828cc53e8d4b9c92d990867a858ea7bb9661ab6cf6ab774",
    "checkpoints/ParseNet-latest.pth": "3d558d8d0e42c20224f13cf5a29c79eba2d59913419f945545d8cf7b72920de2",
    "checkpoints/RetinaFace-R50.pth": "6d1de9c2944f2ccddca5f5e010ea5ae64a39845a86311af6fdf30841b0a5a16d",
    "checkpoints/shape_predictor_68_face_landmarks.dat": "fbdc2cb80eb9aa7a758672cbfdda32ba6300efe9b6e6c7a299ff7e736b11b92f",
    "checkpoints/BFM/similarity_Lm3D_all.mat": "53b83ce6e35c50ddc3e97603650cef4970320c157e75c241c844f29c1dcba65a"
}


def verify_asset(path, name):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != SHA256[name]:
        raise gr.Error(f"SHA-256 mismatch for {path}. Move the file aside and retry.")


def missing():
    todo = []
    for name, size, url in ASSETS:
        dest = Path(name)
        if dest.name == 'BFM.zip' and (dest.parent / 'BFM/similarity_Lm3D_all.mat').is_file():
            target = dest.parent / 'BFM/similarity_Lm3D_all.mat'
            verify_asset(target, target.as_posix())
            continue
        if dest.exists() and dest.stat().st_size != size:
            raise gr.Error(f'{dest} has an unexpected size. Back it up before retrying.')
        if dest.exists():
            verify_asset(dest, name)
        if not dest.exists() or dest.name == 'BFM.zip':
            todo.append((dest, size, url))
    return todo


def prepare(progress):
    todo = missing()
    for i, (dest, size, url) in enumerate(todo):
        progress(0.5 * i / len(todo), desc=f'Preparing {dest.name} ({i+1}/{len(todo)})')
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            part = dest.with_name(dest.name + '.part')
            subprocess.run(['curl', '-fL', '--retry', '3', '-C', '-', '-o', str(part), url],
                           check=True)
            if part.stat().st_size != size:
                raise gr.Error(f'Incomplete download of {dest.name}. Retry to resume.')
            verify_asset(part, dest.as_posix())
            part.rename(dest)
        if dest.name == 'BFM.zip':
            target = dest.parent / 'BFM/similarity_Lm3D_all.mat'
            target.parent.mkdir(exist_ok=True)
            with zipfile.ZipFile(dest) as archive:
                entry, = [x for x in archive.infolist() if Path(x.filename).name == target.name]
                with archive.open(entry) as src, target.with_suffix('.part').open('wb') as out:
                    shutil.copyfileobj(src, out)
            verify_asset(target.with_suffix('.part'), target.as_posix())
            target.with_suffix('.part').rename(target)


def generate(face, audio, progress=gr.Progress()):
    if not face or not audio:
        raise gr.Error('Choose a source and a speech recording first.')
    prepare(progress)
    progress(0.5, desc='Running inference locally')
    job = uuid.uuid4().hex
    result = Path('results') / job
    result.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / (job + Path(face).suffix.lower())
        shutil.copyfile(face, src)
        wav = Path(tmp) / 'speech.wav'
        subprocess.run(['ffmpeg', '-loglevel', 'error', '-i', audio, '-vn',
                        '-ar', '16000', '-ac', '1', str(wav)], check=True)
        subprocess.run([sys.executable, 'inference.py', '--face', str(src),
                        '--audio', str(wav), '--outfile', str(result / 'output.mp4'),
                        '--face_det_batch_size', '2', '--LNet_batch_size', '2'], check=True)
    videos = list(result.glob('*.mp4'))
    if not videos:
        raise gr.Error('No output video. Check face visibility and the terminal log.')
    return str(videos[0])


def build():
    with gr.Blocks(analytics_enabled=False, title='video-retalking') as app:
        gr.Markdown('# video-retalking\nLocal demo · 4.32 GB of release files on first use. '
                    'Cached files are reused. Some detectors may fetch additional weights. '
                    'Use inputs you have permission to process.')
        with gr.Row():
            with gr.Column():
                face = gr.Video(sources=['upload'], label='Source video')
                audio = gr.Audio(type='filepath', sources=['upload'], label='Speech')
                button = gr.Button('Generate', variant='primary')
            video = gr.Video(label='Result')
        button.click(generate, [face, audio], video, concurrency_limit=1)
    return app


if __name__ == '__main__':
    build().queue().launch(server_name='127.0.0.1', share=False, inbrowser=True)
