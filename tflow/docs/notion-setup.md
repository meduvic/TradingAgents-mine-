# ربط سجل البحث بـ Notion (الخطوة 5)

الكتالوج يطلب «قاعدة بحث» تعرف فيها: ماذا جرّبت، على أي بيانات، وماذا كانت النتيجة.
لدينا ثلاثة أشكال للشيء نفسه: `journal/experiments.jsonl` (آلة)،
`journal/research-log.md` (إنسان)، و`journal/experiments.csv` (استيراد يدوي).
هذه الوثيقة تضيف الشكل الرابع: **مزامنة مباشرة** مع قاعدة Notion.

## 1. إنشاء التكامل (مرة واحدة)

1. اذهب إلى <https://www.notion.so/my-integrations> → **New integration** → داخلي.
2. اسمح له بصلاحية **Insert content** فقط (لا تحتاج قراءة صفحات المستخدم).
3. انسخ `Internal Integration Secret` إلى `.env`:

```bash
TFLOW_NOTION_TOKEN=secret_...
```

4. أنشئ قاعدة بيانات (Database) بالأعمدة أدناه، ثم **شاركها** مع التكامل:
   صفحة القاعدة → `⋯` → **Connections** → أضف التكامل.
5. انسخ معرّف القاعدة من رابطها:
   `https://www.notion.so/<workspace>/<DATABASE_ID>?v=...`

```bash
TFLOW_NOTION_DB=32a1...9f
```

## 2. أعمدة القاعدة (أسماؤها جزء من العقد)

| العمود | النوع | يُملأ من |
|---|---|---|
| `Name` | Title | `"{strategy} · {symbol} · {stage}"` |
| `Stage` | Select | research / backtest / validate / paper / live |
| `Strategy` | Text | اسم البوت |
| `Symbol` | Text | الأصل |
| `Timeframe` | Text | الإطار |
| `Verdict` | Text | حكم `validate` (pass / needs-work …) |
| `Notes` | Text | ملاحظات التجربة |
| `Source` | Text | مثال: `csv:BTCUSDT_1h.csv` |
| `Date` | Date | وقت التسجيل |
| `Return %` · `Sharpe` · `Max DD %` · `Trades` | Number | مقاييس الاختبار |

> أي عمود غير موجود في القاعدة يجعل Notion يرفض الصفحة — الأسماء أعلاه ليست اقتراحاً.

## 3. الاستخدام

```bash
tflow journal --push-notion          # يرسل كل التجارب المسجّلة
tflow journal --export-csv           # بديل بلا شبكة: CSV للاستيراد اليدوي
```

السلوك عند الفشل: يُبلّغ عن كل صف فاشل برسالة المنصة، ويكمل الباقي، ويخرج بكود 1 —
صف واحد سيئ لا يوقف سجل البحث.

## 4. لماذا لا تُكتب التجارب تلقائياً؟

`backtest`/`validate` تُسجّل فقط عند تمرير `--journal`. هذا مقصود: السجل يجب أن يكون
**قراراً** («هذه التجربة تستحق التذكّر») لا أرشيفاً لكل تشغيل.
