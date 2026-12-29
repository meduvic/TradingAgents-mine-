# TFlow — بوت تداول آلي «بلا عواطف»

> **الفكرة في سطر:** كل قرار في هذا المشروع يُتخذ بواسطة كود تم اختباره على بيانات تاريخية،
> ثم حُوِّل إلى حياة على حساب ورقي، ثم فقط — بعد ثلاثين يوماً — يُسمح له بلمس مال حقيقي.
> **لا يوجد مكان في هذا المسار لقرار عاطفي.**

TFlow هو تنفيذ عملي لكتالوج بناء بوت التداول (مستند إلى منهج Moon Dev المستوحى من Jim Simons).
كل خطوة من الخطوات الست والعشرين لها مكان محدد في الكود، وفي جدول الربط أدناه.

| | |
|---|---|
| اللغة | Python 3.10+ |
| البيانات | ccxt (100+ منصة) · CSV · مولّد بيانات اصطناعية للاختبار دون إنترنت |
| الاختبار الرجعي | محرك أحداثي خاص (رسوم + انزلاق + وقف/أهداف + دوائر أمان) |
| مقاومة الإفراط | Out-of-Sample · Walk-Forward · Permutation · Monte-Carlo |
| التنفيذ | ورقي · Dry-run · حقيقي عبر ccxt (بمفتاح تداول فقط) |
| المخاطرة | 1–1.5% للصفقة · وقف ATR · دوائر أمان يومية/أسبوعية/شهرية |
| المراقبة | سجل JSONL لكل قرار · تقرير HTML · تنبيهات تلغرام |

---

## ⚠️ اقرأ هذا أولاً

1. **هذا المشروع لا يضمن أرباحاً.** لا يوجد بوت «ثري بين ليلة وضحاها»، والكتالوج نفسه يحذّر من ذلك.
2. **الأداء السابق لا يضمن المستقبل.** لذلك بُني المشروع ليحاول *تكذيب* كل نتيجة جيدة قبل أن تصدّقها.
3. **ابدأ ورقياً.** الإعداد الافتراضي `dry_run: true`؛ ولا يتداول البوت بمال حقيقي إلا بتأكيد صريح في سطر الأوامر.
4. **المفتاح بصلاحية تداول فقط.** لا تُفعّل صلاحية السحب أبداً، وقيّد المفتاح بعنوان IP للخادم.
5. **راجع البوت يومياً.** ليس «شغّله وانسَه».

---

## البدء السريع (بدون إنترنت، بدون مفاتيح، بدون مخاطرة)

```bash
cd tflow
./scripts/setup.sh                              # بيئة افتراضية + مكتبات + config.yaml + .env
# أو يدوياً: pip install -e '.[exchange,dev]'  (ثم الأمر المتاح: tflow بدل python -m tflow)

# 1) اعرض الاستراتيجيات
python -m tflow strategies

# 2) اختبار رجعي على بيانات اصطناعية (تقرير HTML في reports/)
python -m tflow backtest --source synthetic --strategy breakout

# 3) حزمة مقاومة الإفراط (سريعة)
python -m tflow validate --source synthetic --quick

# 4) تشغيل ورقي: 400 شمعة، قرار في كل شمعة، وسجل كامل
python -m tflow paper --source synthetic --iterations 400

# 5) حالة البوت ودوائر الأمان
python -m tflow status
```

ثم مع بيانات حقيقية:

```bash
cp config.example.yaml config.yaml
cp .env.example .env && chmod 600 .env       # ضع المفتاح هنا فقط

python -m tflow fetch --symbol BTC/USDT --timeframe 1h --bars 5000
python -m tflow backtest --source csv --csv data/BTCUSDT_1h.csv
python -m tflow validate --source csv --csv data/BTCUSDT_1h.csv
python -m tflow paper --source ccxt --symbol BTC/USDT --iterations 500

# وبعد 30 يوماً ورقي ناجح فقط:
python -m tflow live --symbol BTC/USDT --i-understand-live-trading
```

---

## كيف يفكر البوت

### دورة RBI

```
┌─────────────┐    ┌──────────────┐    ┌──────────────┐
│  Research   │ →  │   Backtest   │ →  │  Implement   │
│ فكرة + نظام │    │ رسوم وانزلاق│    │ ورقي 30 يوم  │
│  سوق محدد   │    │ + تشويه متعمد│    │ ثم 1$ حقيقي  │
└─────────────┘    └──────────────┘    └──────┬───────┘
       ↑                                      │
       └────────── مراقبة + تطوير ←───────────┘
```

### حلقة القرار (كل شمعة مغلقة فقط)

```
شموع مغلقة  →  مؤشرات (RSI/ATR/BB/Keltner/ADX/Donchian/VWAP/VWMA)
            →  نظام السوق (bull / bear / chop)
            →  الاستراتيجية: إشارة؟ + وقف (1R) + عرض النطاق
            →  هل النظام يسمح؟ (regime) هل دائرة الأمان مفتوحة؟
            →  حجم الصفقة = (رأس المال × 1.25%) ÷ (الدخول − الوقف)
            →  تنفيذ السوق + أمر وقف على المنصة
            →  سجل JSONL + تنبيه تلغرام + حفظ الحالة
```

**قاعدة صارمة:** لا يُستخدم سعر الشمعة الجارية أبداً. القرار على إغلاق الشمعة، والتنفيذ عند فتح الشمعة التالية،
وداخل الشمعة الواحدة إذا لُمس الوقف والهدف معاً يُفترض أن **الوقف** هو الذي ضُرب.

---

## خريطة الكتالوج → الكود

| # | خطوة الكتالوج | أين نُفِّذت | الأمر |
|---|---|---|---|
| 1 | بيانات التصفية (Liquidations) | أعمدة إضافية (`liquidations`, `funding`, `open_interest`) تُمرَّر عبر CSV عبر `normalize_ohlcv` إلى الاستراتيجية دون تعديل المحرك | `fetch` |
| 2 | أنظمة السوق (Regimes) | `tflow/regime.py` — bull/bear/chop + قوة الاتجاه | `scan` |
| 3 | تحديد الاتجاهات | `ema` + `slope` + تحليل متعدد الأطر في `data.prepare_multi_timeframe` | — |
| 4 | مسح حجم السوق | `ExchangeSession.markets_volume` + `scan` | `scan` |
| 5 | تنظيم البحث (Notion) | `tflow/journal.py` — JSONL + Markdown + تصدير CSV لـ Notion | `journal --export-csv` |
| 6 | جمع البيانات | `tflow/data.py` — ccxt مع ترقيم صفحات وكاش CSV + yfinance اختياري | `fetch` |
| 7 | بناء الاختبار الرجعي | `tflow/backtest/engine.py` + معيار الشراء والاحتفاظ مدمج | `backtest` |
| 8 | تقييم النتائج | `metrics.py` + `TARGETS` (الجدول حرفياً) + بطاقة تقييم | `backtest` |
| 9 | تجنب الإفراط | `validation.py` — OOS / Walk-Forward / Permutation / Monte-Carlo | `validate` |
| 10 | بيئة العمل | `pyproject.toml` + `scripts/setup.sh` | — |
| 11 | الاتصال عبر CCXT | `data.ExchangeSession` (rate limit + sandbox + كاش) | `fetch` |
| 12 | المؤشرات الفنية | `tflow/indicators.py` — SMA، EMA، RSI، VWAP، VWMA، BB، ATR، ADX (+ Keltner، Donchian) | — |
| 13 | استراتيجية الاختراق | `strategies/breakout.py` (حجم 1.5×، ADX، فلتر ATR، دخول عند الإغلاق) | `backtest -s breakout` |
| 14 | ضغط Bollinger/Keltner | `indicators.is_squeeze` + `BreakoutStrategy` | — |
| 15 | تعدد الأطر الزمنية | `prepare_multi_timeframe` + `htf_trend` مؤخّر بشمعة كاملة (بلا تسريب) | — |
| 16 | وقف ATR + وقف صلب | `risk.apply_hard_stop` + `size_position` | — |
| 17 | حجم الصفقة | `risk.size_position` — (رأس المال × 1.25%) ÷ المسافة للوقف | — |
| 18 | أهداف الربح | TP1=1.5× النطاق، TP2=3× النطاق، خروج زمني بعد 10 شموع (`engine`) | — |
| 19 | دوائر الأمان | `risk.CircuitBreakers` — يومي 3% / أسبوعي 7% / شهري 15% (محفوظة على القرص) | `status` |
| 20 | تأمين المفاتيح | `.env` + `exchange.credentials()` + `doctor` + مفتاح إيقاف | `doctor` |
| 21 | التشغيل التجريبي | `live.py` + `PaperExecutor` — ورقي كامل ثم dry-run ثم حقيقي | `paper` |
| 22 | النشر على VPS | `deploy/tflow.service` + `deploy/Dockerfile` + سجلات لكل قرار | — |
| 23 | المراقبة | `logs/decisions-*.jsonl` + تلغرام + تقارير HTML | `status` |
| 24 | محفظة بوتات | سجل استراتيجيات (breakout، trend، meanrev) — إضافة بوت = ملف واحد | `strategies` |
| 25 | التطوير والتصحيح | سجل البحث + تشغيل `validate` قبل أي تغيير + اختبارات pytest | `journal` |
| 26 | التوسع | قواعد التوسع موثّقة في `docs/production-checklist.md` | — |

---

## الأوامر

| الأمر | الوظيفة |
|---|---|
| `strategies` | عرض البوتات المتاحة وأنظمة السوق المسموح لها |
| `fetch` | تنزيل الشموع من المنصة إلى CSV (أو توليد بيانات اصطناعية) |
| `backtest` | اختبار رجعي + تقرير HTML/Markdown/CSV + بطاقة تقييم |
| `optimize` | بحث شبكي محدود (24 تركيبة كحد أقصى) مع تحذير من الإفراط |
| `validate` | OOS + Walk-Forward + Permutation + Monte-Carlo + بوابات الإنتاج |
| `walkforward` | اختبار المشي للأمام فقط، مع منحنى مجمّع |
| `scan` | مسح الأحجام وأنظمة السوق والإشارات الحالية (بدون تنفيذ) |
| `paper` | تشغيل ورقي (بيانات اصطناعية أو CSV أو حقيقية) |
| `live` | تداول حقيقي — يتطلب `--i-understand-live-trading` و `dry_run: false` |
| `status` | حالة كل بوت + دوائر الأمان + مفتاح الإيقاف |
| `halt` / `resume` | مفتاح قاتل فوري (ملف `state/HALT`) |
| `reset-breaker` | إعادة ضبط يدوية بعد مراجعة (شهرياً مثلاً) |
| `doctor` | فحص البيئة والأمان قبل أي مال حقيقي |
| `checklist` | كتابة قائمة التحقق قبل التشغيل الحي |
| `journal` | سجل البحث + تصدير CSV لـ Notion |

### أمثلة إخراج حقيقية

```
$ python -m tflow backtest --source synthetic --strategy breakout

=== breakout ===
  عائد: +1.56%   تراجع: -3.33%   شارب: 0.77   صفقات: 16   فوز: 50.0%   PF: 1.352
  شراء واحتفاظ: -44.53%   ألفا: +46.09%   بطاقة التقييم: 5/6

📄 التقرير: reports/backtest-breakout-BTCUSDT/report.html
⚠️  هذه بيانات اصطناعية للعرض فقط — لا تستنتج منها أي توقّع حقيقي.
```

```
$ python -m tflow validate --source synthetic --strategy breakout --quick
البوابات: 4/5  →  needs-work
  ✓ out_of_sample_positive
  ✓ oos_enough_trades
  ✗ walk_forward_robust
  ✓ permutation_significant
  ✓ monte_carlo_survives
```

> لاحظ السطر `✗ walk_forward_robust`: البوت نفسه يرفض ترقية استراتيجية لم تصمد أمام المشي للأمام.
> هذا هو الهدف — الحكم بالبيانات، لا بالحماس.

---

## الاستراتيجيات

| البوت | الفكرة | مسموح في |
|---|---|---|
| `breakout` | ضغط تقلّب (BB داخل Keltner) ثم اختراق Donchian بحجم ≥1.5× وتأكيد ADX واتجاه 4h | bull / bear / chop |
| `trend` | اتجاه EMA50/200 + ارتداد إلى EMA السريع ثم استئناف، مع RSI وإطار أعلى مؤيد | bull / bear فقط |
| `meanrev` | RSI تشبع + خروج عن نطاق Bollinger داخل سوق عرضي، والخروج عند المتوسط | chop فقط |

إضافة بوت جديد: ملف واحد في `tflow/strategies/` + سطر في `REGISTRY`. يدخل تلقائياً في
الاختبار الرجعي والتحقق والمسح والتشغيل الحي.

---

## إدارة المخاطر بالمعادلات

```python
# خطوة 16 — الوقف الأقرب للدخول
stop_atr  = entry - 2.0 * atr(14)          # للشراء
stop_hard = entry * (1 - 0.05)             # سقف 5%
stop      = max(stop_atr, stop_hard)       # الأقرب إلى الدخول

# خطوة 17 — الحجم من المخاطرة، لا من الثقة
qty = (equity * 0.0125) / (entry - stop)
qty = min(qty, equity * max_leverage / entry, max_notional / entry)

# خطوة 19 — دوائر الأمان (مُخزَّنة، لا تُصفَّر بإعادة التشغيل)
daily   -3%  → إيقاف حتى الغد
weekly  -7%  → إيقاف حتى الاثنين
monthly -15% → إيقاف كامل + إعادة ضبط يدوية
```

عند تحقّق الهدف الأول ينتقل الوقف إلى **الدخول + 10% من R** (وليس الدخول تماماً)،
حتى لا يخرجك السوق بسبب الرسوم والانزلاق.

---

## لماذا قد لا تصدّق نتيجةً جيدة؟

كل اختبار يمر بأربع بوابات (`validate`):

1. **Out-of-Sample** — حسّن على 70%، واحكم على 30% لم تُلمس.
2. **Walk-Forward** — أربع نوافذ متعاقبة: تحسين ثم تداول ثم انتقال.
3. **Permutation** — 200 سوق مُشوَّش (نفس التقلب، بلا بنية). إذا كانت أسواق عشوائية تحقق نتائج مشابهة، فالألفا وهم.
4. **Monte-Carlo** — إعادة ترتيب الصفقات 500 مرة لمعرفة مدى سوء التراجع الممكن بنفس الألفا.

وتُطبع النتيجة كـ«بوابات»: `production-candidate` أو `needs-work`.

---

## من الورق إلى المال الحقيقي

| المرحلة | المدة | الحجم | الشرط للانتقال |
|---|---|---|---|
| 1. Backtest + Validate | أيام | — | كل البوابات خضراء |
| 2. Paper (بيانات حقيقية) | 30 يوماً | 0 | نتائج قريبة من الاختبار الرجعي |
| 3. Live رمزي | 30 يوماً | 1$ | تنفيذ سليم، انزلاق مقبول، لا أخطاء |
| 4. توسع | كل 30 يوماً | ×1.25 | تراجع أقل من 15% وأداء مطابق للمتوقع |
| 5. إيقاف | فوري | 0 | دائرة أمان شهري أو خطأ تنفيذ |

التوسع لا يزيد أبداً أكثر من 25% لكل دورة ناجحة، ولا يزيد الحجم بعد أسبوع خاسر.

---

## النشر على خادم (VPS)

```bash
# على الخادم (Ubuntu 22.04+, 1 vCPU / 1 GB يكفي)
sudo adduser --system --home /opt/tflow tflow
sudo -u tflow git clone <repo> /opt/tflow && cd /opt/tflow/tflow
sudo -u tflow python3 -m venv .venv && sudo -u tflow .venv/bin/pip install -e '.[exchange]'
sudo -u tflow cp config.example.yaml config.yaml
sudo -u tflow cp .env.example .env && sudo chmod 600 .env

sudo cp deploy/tflow.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now tflow
journalctl -u tflow -f
```

`systemd` يعيد التشغيل عند السقوط، والخدمة مقيّدة الصلاحيات (`ProtectSystem=strict`).
لا تشغّل البوت على لابتوب (سكون/انقطاع شبكة)، واضبط الساعة: `timedatectl set-ntp true`.

---

## الأمان — قائمة قصيرة

- مفتاح API بصلاحية **تداول فقط** (لا سحب)، مقيّد بـ IP الخادم.
- المفاتيح في `.env` فقط (مستثنى من Git)، بصلاحية ملف `600`.
- `state/HALT` يوقف كل تنفيذ فوراً — أنشئه بأمر `tflow halt` أو بـ `touch state/HALT`.
- أي أمر يتجاوز `max_notional` يُرفض، لا يُصغَّر بصمت.
- أمر الوقف يُرسل إلى المنصة نفسها؛ المراقبة من البوت احتياط فقط.
- إن فشل إرسال أمر الوقف → يُغلق المركز فوراً ويُرسل تنبيه خطأ.

التفاصيل في [`docs/security.md`](docs/security.md).

---

## البنية

```
tflow/
├── tflow/
│   ├── config.py            إعدادات + تحقق صارم (مخاطرة ≤ 1.5%)
│   ├── indicators.py        كل المؤشرات (pandas/numpy فقط، بلا تسريب)
│   ├── regime.py            bull / bear / chop + حالة التقلب
│   ├── data.py              ccxt + كاش + CSV + مولّد اصطناعي + MTF
│   ├── risk.py              الحجم، الوقف الصلب، دوائر الأمان، مفتاح الإيقاف
│   ├── broker.py            تنفيذ ورقي / dry-run / حقيقي + حالة البوت
│   ├── live.py              حلقة القرار لكل شمعة مغلقة
│   ├── backtest/
│   │   ├── engine.py        محرك أحداثي: رسوم، انزلاق، وقف/أهداف، دوائر أمان
│   │   ├── metrics.py       كل المقاييس + بطاقة تقييم الكتالوج
│   │   └── validation.py    OOS / Walk-Forward / Permutation / Monte-Carlo
│   ├── strategies/          breakout / trend / meanrev + سجل
│   ├── report.py            تقرير HTML مستقل (SVG بلا مكتبات) + Markdown
│   ├── alerts.py            تلغرام (stdlib فقط، لا يعطّل التداول)
│   ├── journal.py           سجل البحث + قائمة التحقق
│   └── cli.py               الأوامر
├── tests/                   100+ اختباراً: مؤشرات، محرك، مخاطرة، تحقق، حي
├── deploy/                  systemd + Dockerfile
├── config.example.yaml      إعدادات موثّقة بالعربية
└── docs/                    security · production-checklist · architecture
```

---

## الاختبارات

```bash
python -m pytest -q            # 104 اختباراً في ~20 ثانية
```

تغطي: صحة كل مؤشر (بما فيها منع التسريب المستقبلي)، محرك التنفيذ (الإغلاق/الفتح،
الفجوات، أولوية الوقف، الأهداف الجزئية، الخروج الزمني)، دوائر الأمان (بما فيها
الاستمرار بعد إعادة التشغيل)، الحجم، الإعدادات الخاطئة، دورة حياة البوت الورقي،
والتقارير.

---

## ما لا يفعله هذا البوت (بصراحة)

- لا يقرأ الأخبار ولا المشاعر ولا يتنبأ بالسوق؛ إنه نظام قواعد وانضباط.
- لا يتاجر في آن واحد بأكثر من مركز لكل رمز (حتى الآن) — `max_open_positions` حماية أساسية.
- لا يدعم التحوط أو الشبكات المتقاطعة بين المنصات.
- بوت التمويل (Funding) وبوت الارتباط (Correlation) جاهزان كفتحات في السجل، لكنهما يحتاجان بيانات إضافية.
- المولّد الاصطناعي للعرض والاختبار البرمجي فقط، وليس بديلاً عن بيانات السوق الحقيقية.

---

## الأخطاء الشائعة التي يمنعها الكود

| الخطأ | كيف مُنع |
|---|---|
| تحسين حتى الكمال على بيانات واحدة | `validate` يرفض ما لا يصمد خارج العينة |
| الدخول بلا وقف | لا يوجد مركز بلا `stop`؛ التنفيذ يرفض بدون سعر وقف صالح |
| مخاطرة كبيرة بعد سلسلة خسائر | الحجم مشتق من equity الحالية + دائرة أمان |
| إعادة تشغيل البوت «لتجاوز» الخسارة | دائرة الأمان والدولة محفوظتان على القرص |
| استخدام الشمعة الجارية | `_drop_unclosed` + تنفيذ عند فتح الشمعة التالية |
| تجاهل الرسوم والانزلاق | مضبوطة في الإعدادات، والافتراضي ليس صفراً |
| نسيان من كان في مركز | `state/live-*.json` يُقرأ عند كل إعادة تشغيل |

---

## إخلاء المسؤولية

هذا برنامج تعليمي/هندسي، وليس نصيحة مالية. التداول بالرافعة قد يؤدي إلى خسارة كل رأس المال.
استخدم أموالاً تستطيع خسارتها، وابدأ بأصغر حجم ممكن، وراجع البوت كل يوم.

الترخيص: Apache-2.0 (مطابق للمستودع الأم).
