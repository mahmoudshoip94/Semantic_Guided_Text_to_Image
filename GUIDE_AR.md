# تشغيل مشروع Semantic-Guided Text-to-Image

يستخدم المشروع الآن **FLUX.2 Klein 4B NF4** لتوليد ثلاث صور، مع الحفاظ على تحليل النص، الـScene Graph، والتحقق البصري وتصحيح النص وترتيب النتائج.

## التشغيل على Windows

من فولدر المشروع في PowerShell:

```powershell
.\run.bat
```

الـlauncher بيستخدم `backend\.venv\Scripts\python.exe`، ولو البيئة موجودة في `venv` هيستخدمها. بعد ما الـbackend يبقى جاهز، هيفتح `http://127.0.0.1:8000`. لازم worker واحدة علشان الموديلات والـGPU lock مشتركة.

لو عايز تشغّل الـbackend مباشرة:

```powershell
.\backend\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --workers 1
```

خطوات تثبيت Python وCUDA PyTorch وBitsAndBytes موجودة في [README.md](README.md). لتحميل النسخة الجاهزة NF4 قبل أول تشغيل:

```powershell
.\backend\.venv\Scripts\python.exe -m backend.model
.\backend\.venv\Scripts\python.exe -m modules.feedback.download_model
```

بيتخزن موديل FLUX في `.cache/huggingface` ويتم استخدام نفس الملفات بعد كده. حجم الـcheckpoint حوالي 4.83 GB. الموديلات بتتحمل للذاكرة عند الحاجة.

## طريقة عمل الموديلات

- الموديل `hlhc/FLUX.2-klein-4B-bnb-4bit` مبني على `black-forest-labs/FLUX.2-klein-4B` ويستخدم `Flux2KleinPipeline`.
- الـRectified Flow Transformer والـQwen3 text encoder مضغوطين بـ4-bit NF4 وبيستخدموا BF16 في الحسابات. الـscheduler هو `FlowMatchEulerDiscreteScheduler`، والـVAE هو `AutoencoderKLFlux2`.
- الـprompt بيتحوّل لتمثيل Qwen3 باستخدام القالب الأصلي بحد 512 token شامل القالب. الـlatents وطريقة الـflow والـVAE بيتعامل معاهم الـpipeline الأصلي.
- الإعدادات الافتراضية 4 خطوات، guidance = 1.0، وأبعاد 768 × 768. الأبعاد لازم تكون من مضاعفات 16. الـnegative prompt غير مدعوم في المسار ده.
- موديل Qwen2.5 الموجود في المشروع لفهم النص والتصحيح منفصل عن Qwen3 المستخدم في FLUX.
- الـGPU lock بينظم استخدام CUDA. لو مساحة VRAM كافية، FLUX بيحتفظ بالأوزان NF4 على كارت الشاشة لتقليل ضغط RAM. لو المساحة ضيقة، CPU offload بيتستخدم لما ذاكرة الجهاز تسمح، وGrounding DINO وCLIP ممكن يشتغلوا على CPU عند الحاجة. عند ضغط الذاكرة بيتحرر الكاش من الذاكرة ويُعاد تحميل الموديل من الكاش المحلي.

## استخدام الواجهة

1. اكتب وصف بالإنجليزي فيه objects وأعداد وألوان وعلاقات بسيطة.
2. افتح Generation settings لو محتاج تغيّر seed أو steps أو resolution. قيمة guidance ثابتة عند 1.0.
3. اختار Generate & Verify. المحاولات الثلاثة بتستخدم seed، seed + 1، seed + 2.
4. راقب المرحلة الفعلية وخطوات FLUX. الـScene Graph بيظهر بعد validation، والصورة بتظهر أول ما تتحفظ.
5. قارن المحاولات جنب بعض. Selected best بيوضح اختيار الـbackend. Original / Detections بيبدّل الصور والـoverlays.
6. افتح تفاصيل كل محاولة علشان تشوف الـprompt الحقيقي، التصحيحات، التحسن والتراجع والـchecks، بالإضافة للوقت وذاكرة GPU المسجلة.
7. نزّل الصور والتقارير من الأزرار. التقرير JSON فيه الأدلة والـmetadata وروابط الصور المحلية. نزّل ملفات PNG لوحدها.

## معنى النتائج والتصحيح

- PASS يعني الأدلة بتدعم القيد.
- FAIL يعني فيه اختلاف مؤكد حسب سياسة الـverifier.
- UNKNOWN يعني الأدلة مش كفاية، ومش بيتحسب نجاح أو هدف تصحيح.
- Semantic adherence بيقيس القيود المدعومة. CLIP للتشابه مع النص ويُستخدم عند التعادل.
- Qwen بيحاول يحسّن النص ويصحّح القيود اللي فشلت باستخدام تقرير CV. الـScene Graph الأصلي بيفضل ثابت. لو اقتراح Qwen اترفض، سبب الرفض والـfallback بيتسجلوا في التقرير.
- ترتيب الصور بيبدأ بأعلى نسبة قيود ناجحة، ثم أقل عدد Fail، ثم أعلى CLIP similarity. في التعادل الكامل بيتم اختيار المحاولة الأقدم.

لو الاتصال اتقطع، Reconnect to this run بيرجع لنفس الـjob. لو حصل CUDA OOM، قلّل resolution أو فضّي GPU memory. الصور القديمة بتفضل محفوظة في `outputs/`. التقارير والـjobs موجودة في الذاكرة لحد إغلاق الـbackend، فاحفظ التقارير اللي محتاجها.

نتائج Colab الأولية اللي ذكرها صاحب المشروع (9 صور، 8 صحيحة بالكامل يدويًا، 6.72 ثانية في المتوسط، و5.87 GiB VRAM) مرجع للمقارنة. نتائج التشغيل المحلي والمشاكل المتبقية موثقة في [FLUX_MIGRATION_REPORT.md](FLUX_MIGRATION_REPORT.md).
