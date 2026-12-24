import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

import gradio
from utils.workspace import job_directory


def split_media(path, directory, seconds, video):
    prefix = "video" if video else "audio"
    suffix = ".mp4" if video else ".mp3"
    stream = ["-map", "0:v:0", "-c:v", "copy"] if video else ["-map", "0:a:0"]
    subprocess.run(["ffmpeg", "-i", str(path), *stream, "-f", "segment",
                    "-segment_time", str(seconds), str(directory / (prefix + "%06d" + suffix))],
                   check=True)
    return sorted(directory.glob(prefix + "*" + suffix))


def convert(segment_length, video, audio, progress=gradio.Progress()):
    if not video or not audio:
        raise gradio.Error("Choose a video and audio first.")
    with job_directory("segments") as work:
        if segment_length:
            videos = split_media(video, work, segment_length, True)
            sounds = split_media(audio, work, segment_length, False)
        else:
            videos, sounds = [video], [audio]
        if not videos or len(videos) != len(sounds):
            raise gradio.Error("Segment counts differ. Set segment length to zero and retry.")
        parts = []
        for i in progress.tqdm(range(len(videos))):
            output = work / f"part{i}.mp4"
            subprocess.run([sys.executable, "inference.py", "--face", str(videos[i]),
                            "--audio", str(sounds[i]), "--outfile", str(output)], check=True)
            parts.append(f"file '{output.name}'")
        result = Path("results") / (uuid.uuid4().hex + ".mp4")
        result.parent.mkdir(exist_ok=True)
        if len(parts) == 1:
            # Avoid an extra AAC priming delay from the concat demuxer.
            shutil.copyfile(work / "part0.mp4", result)
            return str(result)
        manifest = work / "segments.txt"
        manifest.write_text("\n".join(parts) + "\n", encoding="utf-8")
        subprocess.run(["ffmpeg", "-f", "concat", "-i", str(manifest),
                        "-c", "copy", str(result)], check=True)
        return str(result)


with gradio.Blocks(
    title="Audio-based Lip Synchronization",
    theme=gradio.themes.Base(
        primary_hue=gradio.themes.colors.green,
        font=["Source Sans Pro", "Arial", "sans-serif"],
        font_mono=['JetBrains mono', "Consolas", 'Courier New']
    ),
) as demo:
    with gradio.Row():
        gradio.Markdown("# Audio-based Lip Synchronization")
    with gradio.Row():
        with gradio.Column():
            with gradio.Row():
                seg = gradio.Number(
                    label="segment length (Second), 0 for no segmentation")
            with gradio.Row():
                with gradio.Column():
                    v = gradio.Video(label='Source Face')

                with gradio.Column():
                    a = gradio.Audio(
                        type='filepath', label='Target Audio')

            with gradio.Row():
                btn = gradio.Button(value="Synthesize",variant="primary")
            with gradio.Row():
                gradio.Examples(
                    label="Face Examples",
                    examples=[
                        os.path.join(os.path.dirname(__file__),
                                     "examples/face/1.mp4"),
                        os.path.join(os.path.dirname(__file__),
                                     "examples/face/2.mp4"),
                        os.path.join(os.path.dirname(__file__),
                                     "examples/face/3.mp4"),
                        os.path.join(os.path.dirname(__file__),
                                     "examples/face/4.mp4"),
                        os.path.join(os.path.dirname(__file__),
                                     "examples/face/5.mp4"),
                    ],
                    inputs=[v],
                    fn=convert,
                )
            with gradio.Row():
                gradio.Examples(
                    label="Audio Examples",
                    examples=[
                        os.path.join(os.path.dirname(__file__),
                                     "examples/audio/1.wav"),
                        os.path.join(os.path.dirname(__file__),
                                     "examples/audio/2.wav"),
                    ],
                    inputs=[a],
                    fn=convert,
                )

        with gradio.Column():
            o = gradio.Video(label="Output Video")

    btn.click(fn=convert, inputs=[seg, v, a], outputs=[o])

if __name__ == "__main__":
    demo.queue().launch()
