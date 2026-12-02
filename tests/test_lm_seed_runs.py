"""Test LM seed reproducibility and checkpoint resumption for Flat and Pooled models.

Task 08 - A1:
1. Twice with seed 1 -> identical final loss.
2. Seed 1 vs seed 2 -> different final loss.
3. Interrupted at step 15 and resumed -> identical to uninterrupted seed-1 run to >= 6 decimals.
"""

import sys
from pathlib import Path
import pytest
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lm.data import FlatLMDataset, PooledLMDataset, flat_collate_fn, pooled_collate_fn
from lm.run_config import seed_everything
from lm.train import build_model, load_checkpoint, save_checkpoint, train_step

FIXED_SENTENCES = [
    "كتب الطالب الدرس في المدرسة بعناية فائقة واهتمام كبير",
    "قرأ المعلم الكتاب الجديد للطلاب في الصباح الباكر",
    "ذهب الأستاذ إلى الجامعة لإلقاء المحاضرة العلمية",
    "جلس الباحث في المكتبة يدرس المخطوطات القديمة بعمق",
    "نجح المهندس في تصميم الجسر الحديدي فوق النهر",
    "شرح الطبيب للمريض أسباب المرض وطريقة العلاج الفعال",
    "استمع الحاضرون إلى الخطاب المؤثر بإعجاب شديد وتقدير",
    "سافر التاجر إلى المدينة الكبيرة لشراء البضائع المتنوعة",
    "زرع الفلاح الأرض الخصبة بالقمح والشعير والزيتون المبارك",
    "كتب الشاعر قصيدة جميلة تعبر عن حبه للوطن",
    "فتح الحارس باب القلعة التاريخية للزوار في الصباح",
    "رسم الفنان لوحة رائعة تمثل الطبيعة الخلابة في الربيع",
    "ألقى العالم محاضرة قيمة عن الفلك والنجوم والمجرات",
    "أتقن الطالب اللغة العربية وقواعد النحو والصرف والبيان",
    "بنى العمال البيت الجديد في وقت قياسي وبجودة",
    "فهم الدارسون المسألة المعقدة بعد شرح طويل ومفصل",
    "نشرت الصحيفة مقالا هاما عن التطور العلمي الحديث",
    "سار القائد مع الجيش نحو النصر بخطى ثابتة",
    "أعدت الأم طعاما شهيا للعائلة بمناسبة العيد السعيد",
    "حفظ الصغير القرآن الكريم في المسجد القريب من بيته",
]

WORDS = [s.split() for s in FIXED_SENTENCES]
WINDOWS = WORDS * 4  # 80 windows ensures at least 40 batches at batch_size=2
VOCAB = {w: i + 1 for i, w in enumerate(sorted(set(w for s in FIXED_SENTENCES for w in s.split())))}
VOCAB_SIZE = len(VOCAB) + 2


def _encode_word(w: str):
    return [VOCAB.get(w, 1)]


def _encode_text(t: str):
    return [VOCAB.get(w, 1) for w in t.split()]


def _run_flat(seed: int, n_steps: int = 30, interrupt_at: int = None, resume_from: Path = None):
    device = torch.device("cpu")
    seed_everything(seed)
    cfg = {"d_model": 32, "n_layers": 2, "n_heads": 2, "max_seq_len": 32, "dropout": 0.0}
    model = build_model("flat", cfg, VOCAB_SIZE, device)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda s: 1.0)

    ds = FlatLMDataset(WINDOWS, encode_fn=_encode_text, max_seq_len=32)
    loader = DataLoader(
        ds,
        batch_size=2,
        shuffle=True,
        collate_fn=flat_collate_fn,
        generator=torch.Generator().manual_seed(seed),
    )

    start_step = 0
    if resume_from:
        ckpt = load_checkpoint(resume_from, model, optimizer, scheduler, device)
        start_step = ckpt["step"]

    final_loss = None
    step = start_step
    for batch_idx, batch in enumerate(loader):
        if batch_idx < start_step:
            continue
        step = batch_idx + 1
        loss = train_step(model, batch, "flat", optimizer, scheduler, device)
        final_loss = loss
        if interrupt_at and step == interrupt_at:
            break
        if step >= n_steps:
            break

    return final_loss, model, optimizer, scheduler, step


def _run_pooled(seed: int, n_steps: int = 30, interrupt_at: int = None, resume_from: Path = None):
    device = torch.device("cpu")
    seed_everything(seed)
    cfg = {
        "d_model": 32,
        "n_layers": 2,
        "n_heads": 2,
        "max_tokens_per_word": 6,
        "num_words": 12,
        "pattern_mode": "free",
        "root_mode": "free",
        "dropout": 0.0,
    }
    model = build_model("pooled", cfg, VOCAB_SIZE, device)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda s: 1.0)

    ds = PooledLMDataset(
        WINDOWS,
        encode_word_fn=_encode_word,
        eow_token_id=VOCAB_SIZE,
        max_tokens_per_word=6,
        num_words=12,
    )
    loader = DataLoader(
        ds,
        batch_size=2,
        shuffle=True,
        collate_fn=pooled_collate_fn,
        generator=torch.Generator().manual_seed(seed),
    )

    start_step = 0
    if resume_from:
        ckpt = load_checkpoint(resume_from, model, optimizer, scheduler, device)
        start_step = ckpt["step"]

    final_loss = None
    step = start_step
    for batch_idx, batch in enumerate(loader):
        if batch_idx < start_step:
            continue
        step = batch_idx + 1
        loss = train_step(model, batch, "pooled", optimizer, scheduler, device)
        final_loss = loss
        if interrupt_at and step == interrupt_at:
            break
        if step >= n_steps:
            break

    return final_loss, model, optimizer, scheduler, step


def test_flat_lm_seed_determinism_and_resumption(tmp_path):
    """Test seed determinism and resumption for Flat LM."""
    # (i) Twice with seed 1 -> identical final loss
    loss1_a, _, _, _, s1_a = _run_flat(seed=1, n_steps=30)
    loss1_b, _, _, _, s1_b = _run_flat(seed=1, n_steps=30)
    assert s1_a == 30 and s1_b == 30
    assert abs(loss1_a - loss1_b) < 1e-6, f"Seed 1 runs diverged: {loss1_a} vs {loss1_b}"

    # (ii) Seed 1 vs seed 2 -> different final loss
    loss2, _, _, _, s2 = _run_flat(seed=2, n_steps=30)
    assert s2 == 30
    assert abs(loss1_a - loss2) > 1e-4, f"Seed 1 and 2 yielded identical loss: {loss1_a} vs {loss2}"

    # (iii) Interrupted at step 15 and resumed -> identical to uninterrupted run to >= 6 decimals
    ckpt_file = tmp_path / "flat_step15.pt"
    _, m_part, opt_part, sch_part, s_part = _run_flat(seed=1, n_steps=30, interrupt_at=15)
    assert s_part == 15
    save_checkpoint(ckpt_file, 15, 15 * 2, 0.0, m_part, opt_part, sch_part, seed=1)

    loss_resumed, _, _, _, s_resumed = _run_flat(seed=1, n_steps=30, resume_from=ckpt_file)
    assert s_resumed == 30
    assert abs(loss1_a - loss_resumed) < 1e-6, (
        f"Resumed run differed from uninterrupted: {loss1_a} vs {loss_resumed}"
    )


def test_pooled_lm_seed_determinism_and_resumption(tmp_path):
    """Test seed determinism and resumption for Pooled LM."""
    # (i) Twice with seed 1 -> identical final loss
    loss1_a, _, _, _, s1_a = _run_pooled(seed=1, n_steps=30)
    loss1_b, _, _, _, s1_b = _run_pooled(seed=1, n_steps=30)
    assert s1_a == 30 and s1_b == 30
    assert abs(loss1_a - loss1_b) < 1e-6, f"Seed 1 runs diverged: {loss1_a} vs {loss1_b}"

    # (ii) Seed 1 vs seed 2 -> different final loss
    loss2, _, _, _, s2 = _run_pooled(seed=2, n_steps=30)
    assert s2 == 30
    assert abs(loss1_a - loss2) > 1e-4, f"Seed 1 and 2 yielded identical loss: {loss1_a} vs {loss2}"

    # (iii) Interrupted at step 15 and resumed -> identical to uninterrupted run to >= 6 decimals
    ckpt_file = tmp_path / "pooled_step15.pt"
    _, m_part, opt_part, sch_part, s_part = _run_pooled(seed=1, n_steps=30, interrupt_at=15)
    assert s_part == 15
    save_checkpoint(ckpt_file, 15, 15 * 2, 0.0, m_part, opt_part, sch_part, seed=1)

    loss_resumed, _, _, _, s_resumed = _run_pooled(seed=1, n_steps=30, resume_from=ckpt_file)
    assert s_resumed == 30
    assert abs(loss1_a - loss_resumed) < 1e-6, (
        f"Resumed run differed from uninterrupted: {loss1_a} vs {loss_resumed}"
    )
