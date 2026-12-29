# الأمان — قبل أي مال حقيقي

## 1. مفتاح API

| الصلاحية | مطلوب؟ | لماذا |
|---|---|---|
| Read (قراءة الرصيد والأوامر) | ✅ | لمعرفة المركز والرصيد |
| Spot / Futures Trade | ✅ | لفتح وإغلاق المراكز |
| **Withdraw (سحب)** | ❌ **ممنوع تماماً** | البوت لا يحتاجها، والمفتاح لا يجب أن يستطيعها |
| Transfer (تحويل بين الحسابات) | ❌ | غير مطلوب |

- قيّد المفتاح بعنوان **IP الخادم** فقط.
- أنشئ مفتاحاً مستقلاً لكل بوت/حساب فرعي.
- لا تضع المفاتيح في `config.yaml` ولا في الكود ولا في Git.

```bash
cp .env.example .env
chmod 600 .env
# ثم حرّر .env بمحرر آمن
```

`.env` مستثنى في `.gitignore` — تحقق قبل أول `git add`:

```bash
git check-ignore -v tflow/.env
```

## 2. طبقات الحماية في الكود

| الطبقة | الملف | السلوك |
|---|---|---|
| مفتاح الإيقاف | `risk.halt` / `broker._assert_tradable` | وجود `state/HALT` يمنع **كل** أمر، حتى الورقي |
| قائمة الرموز المسموحة | `CcxtExecutor._assert_tradable` | أمر برمز خارج `config.symbols` يُرفض |
| سقف القيمة | `risk.max_notional` | أمر أكبر يُرفض (لا يُصغَّر بصمت) |
| حد أدنى | `risk.min_notional` | يمنع صفقات تافهة تُأكلها الرسوم |
| دوائر الأمان | `risk.CircuitBreakers` | إيقاف تلقائي يومي/أسبوعي/شهري، محفوظ على القرص |
| تأكيد حي | `cli.cmd_live` + `build_bot` | يحتاج `--i-understand-live-trading` **و** `dry_run: false` **و** جلسة ccxt |
| أمر وقف على المنصة | `CcxtExecutor.protective_stop` | إن فشل → إغلاق فوري + تنبيه خطأ |
| خادم مقيّد | `deploy/tflow.service` | `ProtectSystem=strict` + مستخدم غير جذري |

## 3. تشغيل آمن على الخادم

```bash
# مستخدم غير جذري
sudo adduser --system --home /opt/tflow tflow
sudo chown -R tflow:tflow /opt/tflow
sudo chmod 700 /opt/tflow/.env

# جدار ناري: لا تفتح أي منفذ — البوت يبادر بالاتصال فقط
sudo ufw enable && sudo ufw default deny incoming

# تحديثات أمنية
sudo apt install -y unattended-upgrades
```

مزامنة الوقت إلزامية (توقيع طلبات المنصة يعتمد على الطابع الزمني):

```bash
sudo timedatectl set-ntp true
timedatectl status | grep synchronized
```

## 4. إجراءات الطوارئ

| الحالة | الأمر |
|---|---|
| إيقاف كل شيء فوراً | `python -m tflow halt --reason "..."` (أو `touch state/HALT`) |
| استئناف بعد المراجعة | `python -m tflow resume` |
| خسارة شهرية 15% | إيقاف تلقائي + `python -m tflow reset-breaker --level monthly` بعد المراجعة |
| فشل أمر الوقف | البوت يغلق المركز ويُرسل تنبيه `error` — راجع المركز يدوياً |
| فقدان الاتصال | لا تُعدّل الحالة يدوياً؛ البوت يقرأ `state/live-*.json` عند العودة |

## 5. معلومات حسّاسة في السجلات

- السجلات تحتوي الأسعار والأحجام والقرارات — لا تحتوي مفاتيح.
- `logs/` و`state/` و`data/` مستثناة من Git، لكنها **ليست** مشفرة: احمِ الخادم.
- لا تشارك تقريراً يحتوي تفاصيل رصيدك علناً.

## 6. قبل أن ترفع `dry_run: false`

```bash
python -m tflow doctor          # يجب أن تمر كل الفحوصات
python -m tflow checklist       # اكتب القائمة واقرأها
python -m tflow status          # تأكد أن لا دائرة أمان مفعّلة
python -m tflow paper --source ccxt --symbol BTC/USDT --iterations 500
```

تذكير: `dry_run: false` وحدها لا تكفي — الأمر الحي يحتاج علماً صريحاً أيضاً.
هذا «قفلان» مقصودان.
