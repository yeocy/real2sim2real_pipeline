from pathlib import Path
import json
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
FONT = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 20)
SMALL = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 15)


def panel(train_id, title, filename):
    width, height = 4 * 360, 2 * 410 + 75
    sheet = Image.new('RGB', (width, height), '#ffffff')
    draw = ImageDraw.Draw(sheet)
    draw.text((20, 12), title, font=FONT, fill='#111111')
    draw.text((20, 42), '256x256 RGB, same pixel coordinates, no alignment or color adjustment; overlay = 50% train + 50% eval', font=SMALL, fill='#555555')
    metrics = {}
    for row, (camera, eval_key) in enumerate([('agentview', 'observation/image'), ('wrist', 'observation/wrist_image')]):
        train = np.asarray(Image.open(ROOT / f'train_demo_{train_id}_{camera}.png').convert('RGB'))
        evaluation = np.asarray(Image.open(ROOT / f'eval_init_000_{camera}.png').convert('RGB'))
        assert train.shape == evaluation.shape == (256, 256, 3)
        overlay = ((train.astype(np.uint16) + evaluation.astype(np.uint16)) // 2).astype(np.uint8)
        difference = np.abs(train.astype(np.int16) - evaluation.astype(np.int16)).mean(axis=2).astype(np.uint8)
        heat = np.zeros_like(train)
        heat[:, :, 0] = np.minimum(difference.astype(np.uint16) * 3, 255).astype(np.uint8)
        heat[:, :, 1] = np.minimum(difference.astype(np.uint16), 255).astype(np.uint8)
        heat[:, :, 2] = np.minimum(difference.astype(np.uint16) // 3, 255).astype(np.uint8)
        metrics[camera] = {'mean_absolute_pixel_difference': round(float(np.abs(train.astype(np.int16)-evaluation.astype(np.int16)).mean()), 2)}
        for col, (label, pixels) in enumerate([
            (f'TRAIN demo_{train_id} · {camera}', train),
            (f'EVAL init_000 · {camera}', evaluation),
            ('50% PIXEL OVERLAY', overlay),
            ('ABSOLUTE DIFFERENCE', heat),
        ]):
            x, y = col * 360, 75 + row * 410
            draw.rectangle((x, y, x + 359, y + 409), fill='#f5f5f5')
            draw.text((x + 10, y + 10), label, font=SMALL, fill='#111111')
            im = Image.fromarray(pixels).resize((360, 360), Image.Resampling.NEAREST)
            sheet.paste(im, (x, y + 42))
    sheet.save(ROOT / filename)
    return metrics


base = panel(0, 'BASE TRAINING SCENE vs ORIGINAL LIBERO EVALUATION', 'overlay_base_demo0_eval0.png')
aug = panel(60, 'AUGMENTED TRAINING SCENE vs ORIGINAL LIBERO EVALUATION', 'overlay_aug_demo60_eval0.png')
(ROOT / 'comparison_metrics.json').write_text(json.dumps({'base_demo0': base, 'aug_demo60': aug}, indent=2) + '\n')
print(json.dumps({'base_demo0': base, 'aug_demo60': aug}))
