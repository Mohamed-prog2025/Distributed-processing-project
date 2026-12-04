# شرح شغل محمد مجدي: PageRank (للمناقشة)

## 1) الفكرة في جملتين
PageRank بيدّي كل node في الجراف درجة أهمية. بنبدأ كل node بنفس القيمة (1/n)، وكل iteration كل node بتوزّع rank بتاعها على الـ nodes اللي بتشاور عليها، لحد ما الـ ranks تثبت (الفرق بين iteration واللي قبلها < `tol`) أو نوصل لـ `max_iter`.

الخوارزمية مكتوبة من الصفر في `algorithms/pagerank.py`. NetworkX مستخدم **في التستات بس** للمقارنة.

## 2) الملفات
| الملف | بيعمل إيه |
|---|---|
| `algorithms/pagerank.py` | `PageRankAlgorithm` (بيتربط بالـ `ExecutionEngine`) + `pagerank_reference` (نسخة loop عادية للمقارنة) |
| `tests/test_pagerank.py` | 13 تست: المقارنة مع NetworkX، الـ 3 modes، الحالات الحدّية |
| `experiments/run_pagerank_experiments.py` | التجارب (P1..P6) والـ CSV والرسومات |

## 3) إزاي مربوط بباقي المشروع
- `PageRankAlgorithm` بيرث من `Algorithm` (جودي) زي الـ K-Means بالظبط، و`iterative = True`. يعني الـ engine هو اللي بيكرر الخطوة المتوازية ويبعت الـ ranks الجديدة للـ workers في كل iteration (ده المطلوب في المشروع: "the workers must receive the updated ranks at every iteration").
- بياخد `data = {"graph": Graph}` (الـ `Graph` بتاع مريم)، فبيشتغل على نفس الجرافات اللي بيشتغل عليها الـ BFS والـ Degree Centrality.
- بيشتغل في الـ 3 modes بنفس الكود: `sequential` و `multiprocessing` و `distributed` (Dask)، وبيستفيد من الـ scheduling والـ monitoring والـ metrics بتاعة الـ engine من غير أي كود زيادة.

```python
from algorithms import Graph, PageRankAlgorithm
from engine import ExecutionEngine

g = Graph(directed=True); g.add_edge("A", "B"); g.add_edge("B", "C"); g.add_edge("C", "A")
r = ExecutionEngine().run(PageRankAlgorithm(), {"graph": g}, mode="multiprocessing", n_workers=2, chunk_size=2)
print(r.result, r.metrics.iterations)
```

## 4) الخطوات بالتفصيل
1. **`split`** (مرة واحدة): بتقسم الـ nodes لـ chunks كل واحد `chunk_size` node. لكل chunk بنجهّز الحاجات اللي ما بتتغيرش: الـ edges بتاعته وقيمة `1/outdeg` لكل edge.
2. **`process_chunk(chunk, ranks)`** (في الـ workers، كل iteration): بياخد الـ ranks الحالية، يحسب مساهمة كل node في الـ chunk، ويرجّع نتيجة **صغيرة وـ sparse**: (الـ nodes اللي وصلها rank، مجموع المساهمات، الـ rank الضايع من الـ dangling nodes).
3. **`update`** (في الـ main process): بيجمّع النتايج بترتيب الـ tasks، يطبّق `(1-α)/n + α·(المساهمات + dangling/n)`، ويحسب الفرق عن الـ iteration اللي فاتت.
4. **ثابت في كل الـ modes**: لأن الجمع بيتم بنفس الترتيب، النتيجة واحدة (الفرق < 1e-12) وعدد الـ iterations واحد.

مصطلحات:
- **Dangling node**: node مالهاش edges خارجة. الـ rank بتاعها بيتوزع بالتساوي على كل الـ nodes (نفس اتفاقية NetworkX).
- **α (damping)** = 0.85.

## 5) التجارب (`python -m experiments.run_pagerank_experiments`)
| التجربة | بتقيس إيه |
|---|---|
| P1 | الوقت والـ RAM للـ 3 modes على جرافات بأحجام مختلفة (nodes / edges) |
| P2 | Speedup و Efficiency مقابل عدد الـ workers |
| P3 | تأثير الـ density (نفس عدد الـ nodes، edges أكتر) |
| P4 | تأثير الـ chunk size (100 / 1,000 / 10,000 / 50,000): الوقت، عدد الـ tasks، الـ worker utilization |
| P5 | تقدير الـ communication overhead: حجم الـ ranks المبعوتة للـ workers في كل iteration + النتايج الراجعة + نسبة الوقت اللي مش حساب |
| P6 | جدول الصحة: كل mode ضد sequential وضد NetworkX وضد الـ loop العادي |

كل قياس بيتكرر 3 مرات والنتيجة هي الـ median، واستبعاد وقت تشغيل الـ pool/cluster (بيتسجل لوحده في `startup_time`).

`--quick` نسخة صغيرة للتجربة بس. **التجارب الكاملة لازم تتشغّل على جهازكم** (الأرقام بتتوقف على عدد الأنوية).

## 6) أسئلة المناقشة المتوقعة
- **ليه PageRank أصعب في التوازي من الـ BFS من sources كتير؟** كل iteration محتاجة نتيجة اللي قبلها (`rank_k+1 = f(rank_k)`)، فمينفعش نشغّل الـ iterations مع بعض. التوازي بس جوه الـ iteration الواحدة، وفي آخرها لازم barrier: كل الـ workers يخلصوا، الـ main يجمع، ويبعت الـ ranks الجديدة. الـ BFS من sources مختلفة شغل مستقل تمامًا، فتوازيه سهل. حتى BFS الواحد بيتقسم على levels كل level بتعتمد على اللي قبله.
- **ليه ممكن الـ multi-core و الـ distributed يطلعوا أبطأ من sequential؟** حساب الـ iteration نفسه خفيف (عمليات NumPy)، لكن كل iteration بنبعت vector بحجم n لكل task ونرجّع partials، وفي الـ Dask بنضيف تكلفة الـ scheduler والـ serialization. لما الجراف صغير أو الـ chunks صغيرة، الـ overhead بيغلب الفايدة. الفايدة بتظهر لما الجراف يكبر والـ chunks تكون كبيرة بما يكفي.
- **ليه الـ chunk الصغير بطيء؟** tasks كتير، كل task بتبعت لها الـ rank vector كله، فالـ communication بيزيد بنفس نسبة عدد الـ tasks (راجع `ranks_sent_mb_per_iter` في `p4_chunk_size.csv`).
- **الـ density بتأثر إزاي؟** edges أكتر = شغل أكتر في كل iteration (وبالتالي نسبة الحساب للـ communication بتتحسن)، وكمان الـ ranks بتستقر في iterations أقل (زي ما بيظهر في P3).
- **إزاي أثبتّ إنها صح؟** `tests/test_pagerank.py` + جدول P6: النتيجة مطابقة لـ NetworkX (فرق < 1e-6 المطلوب، وفعليًا حوالي 1e-11)، والـ 3 modes متطابقين، وحالات حدّية: chunk مش بيقسم الـ nodes بالتساوي، worker واحد، workers أكتر من الـ chunks، node واحدة، جراف من غير edges، self-loops، edges مكررة.

## 7) حدود الشغل
- الـ rank vector كله بيتبعت لكل task في كل iteration (n float64). لجرافات ضخمة جدًا ده الـ bottleneck.
- الجراف كله بيتحمّل في ذاكرة الـ main process.
