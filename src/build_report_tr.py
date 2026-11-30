"""Turkish copy of the PDF report: report/report_tr.html -> report/report_tr.pdf.

Same structure, tables and figures as build_report.py (whose helpers and CSS it
reuses); all numbers are read from the same result files. Narrative text is
Turkish; the figures keep their English axis labels.

    python build_report_tr.py
"""
from __future__ import annotations

import config  # noqa: F401

import html
import subprocess

import pandas as pd

import build_report as B
import labels as L
import report_text_tr
import run_tuning as T

R, F, TAG = B.R, B.F, B.TAG
TASK = {"binary": "Binary", "category": "Beş sınıf", "attack_type": "34 sınıf"}
YESNO = {True: "evet", False: "hayır"}


def results_table(d, task: str) -> pd.DataFrame:
    s = d["sum"][d["sum"]["task"] == task].copy()
    choice = B.svm_choice(d["bt"])[task]
    order = ["KNN", "Decision Tree", choice,
             [x for x in s["label"] if x.startswith("SVM") and x != choice][0],
             "Random Forest", "XGBoost (GPU)"]
    s = s.set_index("label").loc[order].reset_index()
    names = []
    for lab in s["label"]:
        if lab == choice:
            names.append("SVM &mdash; %s <span class='tag'>validation ile seçildi</span>" % lab[5:-1])
        elif lab.startswith("SVM"):
            names.append("<span class='muted'>SVM &mdash; %s (diğer varyant)</span>" % lab[5:-1])
        elif lab == "XGBoost (GPU)":
            names.append("XGBoost (ek model)")
        elif lab == "Random Forest":
            names.append("Random Forest (ek model)")
        else:
            names.append(lab)
    if task == "binary":
        cols = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
        hdr = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"]
    else:
        cols = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]
        hdr = ["Accuracy", "Macro P", "Macro R", "Macro F1", "Weighted F1"]
    return pd.DataFrame({"Model": names, **{h: s[c].to_numpy() for h, c in zip(hdr, cols)}})


def build(d) -> str:
    env, S = d["env"], d["samples"]
    table, img, md = B.table, B.img, B.md
    parts = []
    A = parts.append

    A("""<header class="title">
<h1>Makine Öğrenmesi ile IoT Ağ Saldırısı Tespiti</h1>
<p class="sub">IoT akış kayıtlarının KNN, Decision Tree, SVM, Random Forest ve XGBoost ile ikili,
beş sınıflı ve 34 sınıflı sınıflandırılması</p>
<p class="meta">%s &middot; Siber Güvenlik için Yapay Zekâ &middot; 21 Ekim 2026 &middot;
İngilizce raporun Türkçe kopyası</p>
</header>""" % B.AUTHOR)

    best = d["sum"].assign(score=lambda x: x["f1"].where(x["task"] == "binary", x["macro_f1"]))
    best = best[~best["label"].str.contains("reference")]
    bl = {t: best[best.task == t].sort_values("score").iloc[-1] for t in T.TASKS}
    A("""<section class="abstract"><h2>Özet</h2>
<p>Aynı 46 akış özelliği ve aynı satır bölümleri üzerinde üç denetimli görev çözüldü: saldırı /
benign (2 sınıf), ödevdeki beş kategori ve 34 trafik türü. 200,000 kayıtlık pilotun ardından deney
1 ve 2 milyon kayda büyütüldü; 2M örneklem (1.19M eğitim, 210K validation, 600K test satırı; her
bölümde 34 sınıfın tamamı) KNN tahmin maliyetinin sınırladığı zaman bütçesine sığan en büyük
örneklemdir. Altı modelin her biri yalnızca validation bölümünde ayarlandı ve test bölümünde bir kez
değerlendirildi. 2M örneklemdeki en iyi test skorları: binary F1 <strong>%.4f</strong> (%s), beş
sınıf macro F1 <strong>%.4f</strong> (%s), 34 sınıf macro F1 <strong>%.4f</strong> (%s). Ağaç
toplulukları hem isabette hem çıkarım süresinde öne çıkıyor; KNN ve SVM özellikle accuracy ve
weighted F1'in gizlediği nadir web, zararlı yazılım ve keşif sınıflarında geride kalıyor. Bu
rapordaki tüm metrik değerleri <strong>[0, 1] aralığında orandır</strong>, yüzde değildir; ondalık
ayırıcı olarak nokta kullanılmıştır.</p></section>"""
      % (bl["binary"].score, bl["binary"].label, bl["category"].score, bl["category"].label,
         bl["attack_type"].score, bl["attack_type"].label))

    A("""<h2>1. Veri seti</h2>
<p>Sağlanan IoT akış veri seti CICIoT2023'ün (Neto vd., 2023) özellik kümesine ve etiketlerine
sahiptir: kayıt başına 46 sayısal akış istatistiği (ör. <code>flow_duration</code>,
<code>header_length</code>, TCP bayrak sayıları, protokol göstergeleri, paket boyutu
istatistikleri, <code>iat</code>) ve üç hedef: <code>attack_name</code> (34 sınıf),
<code>attack_step</code> (5 kategori) ve <code>attack_flag</code> (2 sınıf). Eğitim dosyasında
32,688,174 kayıt (9.27 GB CSV), test dosyasında 13,998,405 kayıt (3.97 GB) bulunuyor. Veri son
derece dengesiz: en büyük sınıf <code>ddos-icmp_flood</code> 5,042,066 eğitim kaydına, en küçük
sınıf <code>uploading_attack</code> 883 kayda sahip (5,710 : 1); <code>action</code>
kategorisindeki 19 flood sınıfı tüm kayıtların %95.8'ini oluşturuyor.</p>""")

    A("""<h2>2. Deney düzeni</h2>
<h3>2.1 Veri hazırlama</h3>
<ul>
<li><strong>İnceleme.</strong> Her iki CSV dosyası üzerinde tek bir akış (streaming) geçişi
(pyarrow record batch) ile sütun bazında veri tipleri, NaN/&plusmn;inf sayıları ve değer aralıkları
toplandı. 46 özelliğin tamamı <code>double</code>; <strong>0 NaN ve 0 &plusmn;inf değer</strong>
var, boş etiket yok. Hiçbir sütun kimlik ya da monoton sayaç değil ve sınıfları tek başına kusursuz
ayıran bir özellik yok; neredeyse sabit 12 sütun (biri, <code>telnet</code>, test dosyasında
sabit) tutuldu, bu kullanılan modellerin hiçbirine zarar vermiyor.</li>
<li><strong>Etiket normalizasyonu.</strong> Etiketler küçük harfe çevrildi, boşlukları kırpıldı ve
ayırıcılar (<code>-</code>, <code>_</code>, boşluk) birleştirildi; ardından açık bir eşleme tablosu
uygulandı (<code>benigntraffic</code>&rarr;<code>benign</code>,
<code>ddos-rstfin_flood</code>&rarr;<code>ddos-rstfinflood</code>). Her etiket
<code>ATTACK_STEPS</code> ile karşılaştırıldı ve kod tam olarak 34 kanonik sınıf olduğunu doğruluyor
(assert). Bu sürümde 34 ham etiketin hepsi zaten kanonikti: eşleşmeyen 0 değer, yeniden etiketlenen
0 kayıt. <code>attack_step</code> ve <code>attack_flag</code> kanonik <code>attack_name</code>'den
türetildi; 46.7M kaydın tamamı üzerinde yapılan kontrol, sağlanan sütunlarla 0 uyuşmazlık buldu.</li>
<li><strong>Geçersiz kayıtlar.</strong> Yok: 0 kayıt silindi ya da değiştirildi. Yine de her
pipeline'da medyan <code>SimpleImputer</code> bulunuyor.</li>
<li><strong>Tekrarlı kayıtlar ve çelişkili etiketler.</strong> Özellik vektörleri float64
hassasiyetinde, birbirinden bağımsız iki 64-bit hash ile karşılaştırıldı (0 çakışma; bir örneklem
üzerinde birebir doğrulandı). float32 bir kopya <code>iat</code> gibi değerleri yuvarlayıp %22.5
sahte tekrar üretecekti. Eğitim dosyasında 20, test dosyasında 3 tekrarlı satır vardı (çıkarıldı;
32,688,174&rarr;32,688,154 ve 13,998,405&rarr;13,998,402); <strong>0 çelişkili etiket grubu</strong>
var. Özellik vektörü eğitimde de bulunan 11 test kaydı ayrıca çıkarıldı (test: 13,998,391); böylece
birebir aynı hiçbir kayıt hem eğitim hem değerlendirme bölümünde yer almıyor. Validation seti
tekrarlardan arındırılmış eğitim satırlarından çekiliyor.</li>
<li><strong>Hedef sızıntısı.</strong> Üç hedef sütunu her görevde <code>X</code>'ten çıkarıldı;
hiçbir hedef başka bir hedefi tahmin etmek için kullanılmadı.</li>
</ul>""")

    rows = []
    for t, name in (("pilot", "Pilot 200K"), ("n1m", "1M"), ("n2m", "2M (en büyük)")):
        s = S[t]
        rows.append({"Örneklem": name, "Train": s["n_rows"]["train"],
                     "Validation": s["n_rows"]["val"], "Test": s["n_rows"]["test"],
                     "Sınıf başına üst sınır (train havuzu)": s["train_cap_per_class"],
                     "En küçük sınıf train / val / test": "%d / %d / %d" % (
                         s["min_class_rows"]["train"], s["min_class_rows"]["val"],
                         s["min_class_rows"]["test"]),
                     "Sınıflar": "34 / 34 / 34"})
    A("""<h3>2.2 Örnekleme ve bölümler</h3>
<p>Verilen train/test ayrımı korundu ve her örneklem 70/30 oranını koruyor. <strong>Eğitim
havuzu</strong> (train + validation) sınıf başına bir üst sınır (cap) kullanıyor: her sınıf C üst
sınırına kadar tüm kayıtlarıyla katılıyor; C, toplam hedefe ulaşacak şekilde ikili arama ile
bulunuyor. Böylece nadir sınıflar tamamen dahil ediliyor ve hiçbir sınıf kaybolamıyor.
<strong>Test</strong> örneklemi gerçek sınıf karışımıyla orantılı (test metrikleri gerçekçi trafiği
tanımlasın diye), ancak nadir sınıf metrikleri bir iki kayıt üzerinden hesaplanmasın diye sınıf
başına en az 50 kayıt alt sınırı var. Validation alt kümesi (havuzun %15'i) <code>attack_name</code>'e
göre stratified ayrılıyor; bu iki kaba hedefi de otomatik olarak stratifiye ediyor. Çekilişler sınıf
başına ayrı bir rastgele akış kullanıyor (<code>default_rng([42, class])</code>); yalnızca satır
indeksleri saklanıyor ve üç görev ile tüm modeller aynı satırları kullanıyor. 2M örneklemin bölüm
bazlı sınıf sayıları Ek B'de.</p>""")
    A(table(pd.DataFrame(rows), "Tablo A. Örneklemler. 2M örneklem uygulanabilir en büyük örneklem "
            "(Bölüm 3.6); pilot ve 1M sonuçları ayrı sonuç setleri olarak raporlandı."))
    A("""<p class="small"><em>Üst sınır politikasının sonucu:</em> en nadir yedi sınıf (750&ndash;3,485
eğitim satırı) pilotta zaten tam; daha büyük bir örneklem yalnızca büyük 27 sınıfa satır ekliyor ve
eğitimdeki dengesizlik artıyor (200K'da yaklaşık 6:1, 1M'de 35:1, 2M'de 76:1). Bu, sonuçların
yorumunu değiştirir: modeller eğitim dosyasının yeniden dengelenmiş %4.3'lük bir alt kümesiyle
eğitilip doğal karışım üzerinde değerlendiriliyor.</p>""")

    sc = d["scaler"].copy()
    sc.columns = ["Görev", "Model", "Yok", "Standard", "log1p + Standard", "Quantile",
                  "En iyi ölçekli"]
    sc["Görev"] = sc["Görev"].map(TASK)
    A("""<h3>2.3 Ön işleme ve sınıf dengesizliği</h3>
<p>Her tahminleyici bir sklearn <code>Pipeline</code>'ı (imputer &rarr; isteğe bağlı ölçekleyici
&rarr; model); bu sayede her dönüştürücü yalnızca eğitim satırlarına fit ediliyor ve validation ile
test satırlarına değiştirilmeden uygulanıyor. Ağaç modelleri ölçeklenmiyor. KNN ve SVM için dört
seçenek pilot validation setinde karşılaştırıldı (Tablo B); ödev ölçekleme istediğinden nihai
pipeline'lar her model ailesi için en iyi <em>ölçekli</em> seçeneği (üç görevin ortalamasında en
yüksek skor) kullanıyor: <strong>KNN ve LinearSVC: QuantileTransformer</strong> (normal çıktı),
<strong>RBF SVC: işaretli log1p + StandardScaler</strong>. Yeniden örnekleme (resampling)
kullanılmadı. Sınıf ağırlıklandırması: Decision Tree ve iki SVM için
<code>class_weight="balanced"</code>, Random Forest için <code>"balanced_subsample"</code>,
XGBoost için dengelenmiş satır bazlı <code>sample_weight</code>.</p>""")
    A(table(sc, "Tablo B. Ölçekleme seçenekleri, pilot validation seti (binary: F1; diğerleri: "
            "macro F1)."))

    A("""<h3>2.4 Modeller, ayar ve seçim</h3>
<p>Her görev için altı model ayrı ayrı eğitildi. SVM iki şekilde uygulandı: RBF çekirdekli
<code>SVC</code> (çok sınıf stratejisi <strong>one-vs-one</strong>, 34 sınıf için 561 ikili problem)
ve <code>LinearSVC</code> (doğrusal çekirdek, <code>OneVsRestClassifier</code> ile
<strong>one-vs-rest</strong>, primal formülasyon). Random Forest ve XGBoost ek modellerdir.
Hiperparametreler <strong>yalnızca validation bölümünde</strong> seçildi (binary: pozitif sınıf
Attack olmak üzere F1; beş ve 34 sınıf: macro F1); test bölümü seçilen konfigürasyonlar için bir kez
kullanıldı. Her ızgara kütüphane varsayılan konfigürasyonunu içeriyor; bu, baseline ile ayarlanmış
(tuned) karşılaştırmasındaki <em>baseline</em>'dır (Tablo 6).</p>""")
    grid = pd.DataFrame([
        ["KNN", "k {3,5,7,11} &times; metric {euclidean, manhattan} &times; weights {uniform, distance}", 16, "tüm eğitim satırları"],
        ["Decision Tree", "max_depth {8,16,24,32,none} &times; min_samples_leaf {1,5,20} &times; criterion {gini, entropy}", 30, "&le; 300,000 stratified; tüm satırlarla yeniden eğitim"],
        ["SVM (RBF SVC)", "C {0.1,1,10,100} &times; gamma {scale, 0.005, 0.05, 0.5}", 16, "20,000 stratified (nihai model de)"],
        ["SVM (LinearSVC)", "C {0.01, 0.1, 1, 10, 100}", 5, "tüm eğitim satırları"],
        ["Random Forest", "n_estimators {100,300} &times; max_depth {none,30,15} &times; max_features {sqrt, 0.5}", 12, "&le; 300,000 stratified; tüm satırlarla yeniden eğitim"],
        ["XGBoost", "n_estimators {200,500} &times; max_depth {6,10} &times; learning_rate {0.1,0.3} &times; reg_lambda {1,10}", 16, "&le; 300,000 stratified; tüm satırlarla yeniden eğitim"],
    ], columns=["Model", "Arama uzayı", "Görev başına konfig.", "Ayar için eğitim satırları"])
    A(table(grid, "Tablo C. Hiperparametre ızgaraları."))
    A("""<ul class="small">
<li><strong>RBF SVC &mdash; algoritmik kapasite kısıtı.</strong> Çekirdekli SVM eğitimi satır
sayısıyla kabaca karesel ile kübik arasında ölçekleniyor, one-vs-one şeması problem sayısını
katlıyor ve tahmin süresi destek vektörü sayısıyla büyüyor. Bu nedenle RBF SVC her örneklem
boyutunda, hem ayar hem nihai model için 20,000 satırlık stratified bir alt kümeyle eğitildi. Diğer
tüm modellerle aynı tam test setinde değerlendirildi.</li>
<li><strong>Ağaç modelleri</strong> en fazla 300,000 satırlık stratified bir eğitim alt kümesinde
(aynı validation seti) ayarlandı ve seçilen konfigürasyon tüm eğitim bölümüyle yeniden eğitildi.</li>
<li><strong>KNN</strong>: her metrik için <code>kneighbors</code> validation satırlarında k = 11 ile
bir kez çalıştırıldı; daha küçük k değerleri ve iki ağırlıklandırmanın tahminleri bu komşu
listesinden scikit-learn'ün oylama kuralıyla türetildi (pilotta <code>predict</code> ile birebir aynı
olduğu doğrulandı). Tablo 4'teki KNN tahmin süreleri nihai modelin normal <code>predict</code>
çağrısıyla ölçüldü.</li>
<li><strong>LinearSVC</strong> başta yavaştı (119,000 satırda 636 s, 34 sınıf). Neden çözücü seçimi
değil, kötü koşullu ve çok çarpık girdiydi: QuantileTransformer sonrasında primal çözücü binlerce
yerine 43 iterasyon gerektiriyor ve one-vs-rest problemleri paralel koşuyor; sonuç 31 s ve daha
yüksek macro F1 (0.678; önce 0.508). <code>SGDClassifier(hinge)</code> 7&times; daha hızlı ama 0.04
daha kötüydü; Nystroem özellikleri + LinearSVC 0.718'e ulaştı ama 11&times; daha yavaştı ve yalnızca
bir pilot bulgusu olarak tutuldu (Ek D).</li>
<li><strong>XGBoost ağırlıklandırması</strong> 1M koşusundan sonra eklendi: ağırlıksız hâlde, eğitim
dengesizliği arttıkça nadir sınıf F1'i düştü (34 sınıf macro F1 200K'da 0.867 &rarr; 1M'de 0.834);
dengelenmiş ağırlıklarla 1M'de 0.873. Raporlanan tüm XGBoost sonuçları ağırlıklıdır; ağırlıksız
koşular saklandı.</li>
</ul>""")

    cpu = env["cpu"]
    A("""<h3>2.5 Zamanlama protokolü ve ortam</h3>
<p><em>Train (s)</em>, tüm pipeline'ın (imputer, ölçekleyici ve model) nihai eğitim satırlarına
duvar saati (wall-clock) fit süresidir. <em>Predict (s)</em>, tüm test bölümü üzerinde
<strong>600,000 kayıtlık tek bir batch</strong> ile yapılan tek bir <code>predict</code> çağrısıdır;
ön işleme <strong>dahildir</strong>; ms/örnek = predict saniyesi / 600,000 &times; 1000. Donanım: AMD
dizüstü CPU (x86-64, family 25), %d çekirdek / %d thread, %.1f GB RAM, %s (yalnızca XGBoost
kullandı), %s %s, Python %s. CPU üzerinde paralel çalışan tahminleyiciler, dizüstü bilgisayarın 32
thread'lik tam yük altında beklenmedik şekilde kapanmasının ardından <strong>8 worker</strong> ile
sınırlandı. Aynı iş yüküne sahip tekrarlı KNN tahminleri yaklaşık %%25 oynadı (2,174&ndash;2,793 s);
süreler bu hassasiyette gösterge niteliğindedir.</p>"""
      % (cpu["physical_cores"], cpu["logical_cores"], env["memory"]["total_gb"], env["gpu"],
         env["os"]["system"], env["os"]["release"], env["python"]["version"]))

    A("""<h2>3. Sonuçlar (2M örneklem, test bölümü)</h2>
<p>Tüm modeller aynı 600,000 test kaydında değerlendirildi (14,110 benign, 585,890 saldırı). İki SVM
satırı gösteriliyor: <em>validation</em> skoru daha iyi olan varyant, ödev tablolarındaki "SVM"
satırıdır; diğer varyant bütünlük için listelendi. Her sütunun en iyi değeri kalın.</p>""")
    t1 = results_table(d, "binary")
    A("<h3>3.1 Görev 1 &mdash; İkili (binary) sınıflandırma</h3>")
    A(table(t1, "Tablo 1. Görev 1: binary sınıflandırma sonuçları (pozitif sınıf = Attack; oran).",
            bold_max=list(t1.columns[1:])))
    A("""<p>Tüm modeller 0.993 F1'i aşıyor, çünkü test setinin %97.6'sı saldırı ve
<code>action</code> flood'ları kolayca ayrılabiliyor. Bilgilendirici farklar benign recall'unda ve
skor tabanlı metriklerde: ROC-AUC, skorları neredeyse ikili olan Decision Tree (0.895) ve RBF SVC
(0.906) için düşük (saf yapraklar; 20,000 satırla eğitilmiş bir modelin tek karar değeri),
topluluklar ise 0.9995&ndash;0.9998'e ulaşıyor.</p>""")
    A('<div class="row2">%s%s</div>' % (
        img(F / TAG / "report_cm_binary__xgb.png", "100%", "Şekil 1a. XGBoost, binary."),
        img(F / TAG / "report_cm_binary__rf.png", "100%", "Şekil 1b. Random Forest, binary.")))

    t2 = results_table(d, "category")
    A("<h3 class='pb'>3.2 Görev 2 &mdash; Beş sınıflı kategori sınıflandırması</h3>")
    A(table(t2, "Tablo 2. Görev 2: beş sınıflı kategori sınıflandırması sonuçları (oran).",
            bold_max=list(t2.columns[1:])))
    pc = pd.read_csv(R / ("final_%s" % TAG) / "category__xgb__per_class.csv")
    pc2 = pd.read_csv(R / ("final_%s" % TAG) / "category__rf__per_class.csv")
    pcd = pd.DataFrame({"Kategori": pc["class"], "Destek": pc["support"],
                        "XGB precision": pc["precision"], "XGB recall": pc["recall"],
                        "XGB F1": pc["f1"], "RF precision": pc2["precision"],
                        "RF recall": pc2["recall"], "RF F1": pc2["f1"]})
    A(table(pcd, "Tablo 2a. En iyi iki beş sınıflı modelin sınıf bazlı sonuçları."))
    A('<div class="row2">%s%s</div>' % (
        img(F / TAG / "report_cm_category__xgb.png", "100%", "Şekil 2a. XGBoost, beş sınıf."),
        img(F / TAG / "report_cm_category__rf.png", "100%", "Şekil 2b. Random Forest, beş sınıf.")))
    A("""<p><code>action</code> her ağaç modeli tarafından kusursuz ayrılıyor. Zor kategoriler
<code>benign</code> (recall 0.85&ndash;0.89; reconnaissance ve infection ile karışıyor) ve
<code>persistence</code> (yalnızca <code>backdoor_malware</code>, 50 test kaydı, recall
0.58&ndash;0.60; çoğunlukla infection olarak tahmin ediliyor). <code>action</code> test kayıtlarının
%95.8'ini oluşturduğu için weighted F1 her modelde &ge; 0.98.</p>""")

    rare = pd.read_csv(d["disc"] / "q6_rare_class_f1.csv")
    short = {"SVM (LinearSVC, OvR)": "LinearSVC", "SVM (RBF SVC, OvO)": "RBF SVC",
             "XGBoost (GPU)": "XGBoost"}
    rare.columns = ["Sınıf", "Train satırı", "Test satırı"] + [short.get(c, c) for c in rare.columns[3:]]
    t3 = results_table(d, "attack_type")
    A("<h3 class='pb'>3.3 Görev 3 &mdash; 34 sınıflı trafik/saldırı türü sınıflandırması</h3>")
    A(table(t3, "Tablo 3. Görev 3: 34 sınıflı trafik/saldırı türü sınıflandırması sonuçları (oran).",
            bold_max=list(t3.columns[1:])))
    for fname, n, cap in (("q3_top_pairs_count_rf.csv", 10, "Tablo 3a. En sık 34 sınıf "
                           "karışıklıkları, Random Forest (test kaydı sayısı)."),
                          ("q3_top_pairs_rate_rf.csv", 8, "Tablo 3b. Gerçek sınıfın büyüklüğüne "
                           "oranla en büyük 34 sınıf karışıklıkları, Random Forest.")):
        tc = pd.read_csv(d["disc"] / fname).head(n)
        A(table(pd.DataFrame({"Gerçek sınıf": tc["true_class"], "Tahmin": tc["predicted_class"],
                              "Kayıt": tc["records"], "Gerçek sınıf payı": tc["share_of_true_class"],
                              "Aynı kategori": tc["same_category"].map(YESNO)}), cap))
    A(table(rare, "Tablo 3c. En nadir sekiz sınıfın sınıf bazlı F1'i (34 sınıflı görev). Her model "
            "ve görev için sınıf bazlı precision, recall, F1 ve destek: "
            "results/final_n2m/*__per_class.csv; Random Forest: Ek E.", nd=3))
    A(img(F / TAG / "report_cm_attack_type__rf.png", "100%",
          "Şekil 3. Random Forest, 34 sınıf, satır bazlı normalize confusion matrix. Sınıflar "
          "kategoriye göre gruplu (çizgiler); payı &ge; 0.05 olan hücreler etiketli. Vektör grafik: "
          "ayrıntı için yakınlaştırın.", "full"))
    A(img(F / TAG / "report_cm_attack_type__xgb.png", "100%",
          "Şekil 4. XGBoost, 34 sınıf, satır bazlı normalize confusion matrix.", "full pb"))

    bt = d["bt"].copy()
    bt["task"] = bt["task"].map(TASK)
    bt = bt[["task", "label", "val_score_baseline", "val_score_tuned", "gain", "n_configs",
             "tuning_rows"]]
    bt.columns = ["Görev", "Model", "Baseline (val)", "Tuned (val)", "Kazanç", "Konfig.",
                  "Ayar satırı"]
    A("<h3 class='pb'>3.4 Baseline ve ayarlanmış (tuned) konfigürasyon</h3>")
    A(table(bt, "Tablo 6. Varsayılan (baseline) ve seçilen (tuned) konfigürasyonun validation "
            "skoru (binary: F1; diğerleri: macro F1). Seçilen hiperparametreler: Ek A."))

    t4 = d["sum"][~d["sum"]["label"].str.contains("reference")].copy()
    t4["o"] = t4["task"].map({t: i for i, t in enumerate(T.TASKS)})
    t4["m"] = t4["label"].map({T.LABELS[m]: i for i, m in enumerate(B.MODELS)})
    t4 = t4.sort_values(["o", "m"])
    t4d = pd.DataFrame({"Görev": t4["task"].map(TASK), "Model": t4["label"],
                        "Train satırı": t4["n_train_final"], "Train (s)": t4["fit_s"],
                        "Predict (s)": t4["predict_s"],
                        "Predict (ms/örnek)": t4["predict_ms_per_sample"]})
    A("<h3>3.5 Zamanlama</h3>")
    A(table(t4d, "Tablo 4. Zamanlama sonuçları, her görev&ndash;model çifti için bir satır (2M "
            "örneklem; test batch = 600,000 kayıt, ön işleme dahil).",
            nd={"Train (s)": 1, "Predict (s)": 2, "Predict (ms/örnek)": 4}))

    piv = d["lc"].pivot_table(index=["task", "label"], columns="total_records",
                              values="test_score").reset_index()
    piv["task"] = piv["task"].map(TASK)
    piv.columns = ["Görev", "Model", "200K", "1M", "2M"]
    A("""<h3>3.6 Ölçekleme deneyi: 200K, 1M ve 2M</h3>
<p>Her örneklem kendi ayarı ve kendi test setiyle (aynı politikayla çekilmiş 60K / 300K / 600K
kayıt) ayrı bir sonuç setidir; bu yüzden noktalar birebir aynı test satırlarında ölçülmedi. Büyük
örneklemler, bundan faydalanabilen modellere yardımcı oluyor: Random Forest (34 sınıf 0.864
&rarr; 0.900), XGBoost (0.866 &rarr; 0.884) ve KNN (0.690 &rarr; 0.723). RBF SVC faydalanamıyor,
çünkü 20,000 eğitim satırında kalıyor. LinearSVC ve Decision Tree, nadir sınıfların eğitimdeki payı
düştükçe bu sınıflarda biraz kaybediyor. Uygulanabilir en büyük örneklem 2M oldu: tam koşusu (altı
modelin ayarı ve nihai test değerlendirmesi) 5.7 saat hesaplama sürdü; bunun 3.7 saati nihai
değerlendirmeydi ve çoğunluğu, maliyeti eğitim boyutu çarpı test boyutuyla büyüyen KNN tahminiydi.
5M bir örneklem 20 saatin üzerinde tahmin edildi ve denenmedi.</p>""")
    A(table(piv, "Tablo 5. Örneklem boyutuna göre test skoru (binary: F1; diğerleri: macro F1)."))
    A(img(F / "learning_curve_score.png", "100%", "Şekil 5. Ayarlanmış modellerin örneklem "
          "boyutuna göre test skoru. Her panelin kendi y aralığı var."))
    A(img(F / "learning_curve_fit_time.png", "100%", "Şekil 6. Nihai modelin örneklem boyutuna göre "
          "eğitim süresi (log ölçek; seçilen konfigürasyon boyutlar arasında farklı olabilir)."))
    A(img(F / "learning_curve_predict_time.png", "100%", "Şekil 7. Örneklem boyutuna göre test "
          "seti tahmin süresi (log ölçek; test seti örneklemle birlikte büyüyor)."))

    A("<h2 class='pb'>4. Tartışma</h2>")
    for i, (q, a) in enumerate(report_text_tr.DISCUSSION, 1):
        A("<h3>S%d. %s</h3>%s" % (i, html.escape(q), md(a)))
        if i == 5:
            A(img(F / "q5_complexity_sweep.png", "100%", "Şekil 8. Model karmaşıklığına göre "
                  "eğitim ve validation macro F1 (pilot, 34 sınıf; mavi: validation, turuncu: "
                  "eğitim satırları)."))
        if i == 7:
            q7 = pd.read_csv(d["disc"] / "q7_tradeoff.csv")
            q7["task"] = q7["task"].map(TASK)
            q7["pareto"] = q7["pareto"].map({True: "evet", False: ""})
            q7 = q7[["task", "label", "score", "predict_ms_per_sample", "pareto"]]
            q7.columns = ["Görev", "Model", "Test skoru", "Predict (ms/örnek)", "Pareto-optimal"]
            A(table(q7, "Tablo 7. Performans ve çıkarım süresi (test, 2M örneklem)."))

    A("""<h2>5. Sonuç</h2>
<p>IoT akış verisinin 2 milyon kayıtlık, sınıf üst sınırlı örnekleminde gradient boosting ağaçları
ve random forest üç hedefin hepsinde en isabetli modeller (binary F1 0.998, beş sınıf macro F1 0.875,
34 sınıf macro F1 0.900) ve tek Decision Tree ile birlikte çıkarımda açık ara en hızlılar. 1'e yakın
accuracy ve weighted F1 değerlerini flood saldırıları belirliyor; asıl zorluk, yalnızca macro
ortalamalı ve sınıf bazlı metriklerin ortaya çıkardığı küçük bir düşük hacimli sınıf kümesinde
(web saldırıları, backdoor malware, keşif taramaları ve bunlara benzeyen benign trafik). Ölçekleme
kararları mesafe ve çekirdek tabanlı modeller için hem isabette hem maliyette önemli; daha büyük
örneklemler dengesizliği artırdıkça sınıf ağırlıklandırması vazgeçilmez hâle geliyor. Bölme kayıt
düzeyinde rastgele olduğundan tüm skorlar, görülmemiş cihazlar, oturumlar ya da capture'lar açısından
iyimserdir.</p>""")

    rows = []
    for k, v in d["hp"].items():
        task, m = k.split("/")
        if m == "knn_unscaled":
            continue
        p = ", ".join("%s=%s" % (a, b) for a, b in v["params"].items())
        rows.append({"Görev": TASK[task], "Model": T.LABELS[m], "Ölçekleme": v["scaling"],
                     "Seçilen hiperparametreler": p})
    A("<h2 class='pb'>Ek A. Nihai hiperparametreler (2M örneklem)</h2>")
    A(table(pd.DataFrame(rows), "Tablo A1. Seçilen konfigürasyonlar. Sabit ayarlar: "
            "random_state=42; DT/SVM class_weight='balanced'; RF class_weight='balanced_subsample', "
            "n_jobs=8; XGBoost tree_method='hist', device='cuda', dengelenmiş sample_weight; "
            "LinearSVC dual=False, tol=1e-4, max_iter=5000, OvR n_jobs=8; RBF SVC cache_size=1000. "
            "Pilot ve 1M konfigürasyonları: results/final_{pilot,n1m}_hyperparameters.json."))

    c = d["counts"].copy()
    c = c[["attack_step", "train", "val", "test"]].reset_index()
    c = c.merge(d["s3"][["train_before", "train_after", "test_before", "test_after"]],
                left_on="attack_name", right_index=True)
    c.columns = ["Sınıf", "Kategori", "Train", "Val", "Test", "Tam train önce", "Tam train sonra",
                 "Tam test önce", "Tam test sonra"]
    c["o"] = c["Kategori"].map({s: i for i, s in enumerate(L.STEP_ORDER)})
    c = c.sort_values(["o", "Sınıf"]).drop(columns="o")
    tot = {"Sınıf": "<strong>toplam</strong>", "Kategori": ""}
    for col in c.columns[2:]:
        tot[col] = c[col].sum()
    c = pd.concat([c, pd.DataFrame([tot])], ignore_index=True)
    A("<h2 class='pb'>Ek B. Sınıf başına kayıt sayıları</h2>")
    A(table(c, "Tablo B1. Sınıf başına kayıtlar: temizlik öncesi ve sonrası tam dosyalar (tekrarlar "
            "ve train/test çakışması çıkarıldı) ve 2M örneklemin train / validation / test bölümleri. "
            "Beş sınıflı ve binary hedeflerin sayıları kategori sütunundan çıkar. Pilot ve 1M: "
            "results/step45_{pilot,n1m}_class_counts.csv.", cls="dense"))

    pk = pd.Series(env["packages"]).reset_index()
    pk.columns = ["Paket", "Sürüm"]
    A("<h2 class='pb'>Ek C. Tekrar üretilebilirlik</h2>")
    A("""<ul class="small">
<li><strong>Rastgele tohumlar (seed):</strong> numpy, Python, tüm scikit-learn tahminleyicileri,
XGBoost, validation ayrımı ve stratified alt kümeler için <code>RANDOM_STATE = 42</code>; sınıf
başına örnekleme akışları <code>default_rng([42, class_code])</code> (test örneklemi: seed 43).</li>
<li><strong>Kod:</strong> <code>src/</code> (adım başına bir script);
<code>notebooks/iot_attack_detection.ipynb</code> bunları sırasıyla yönetiyor ve belgeliyor.
<code>RUN_EXPERIMENTS = True</code> ile notebook tüm hattı yeniden koşuyor (yaklaşık 8 saat; her
sonuç biter bitmez <code>results/runs/</code> altına yazılıyor ve mevcut sonuçlar atlanıyor).</li>
<li><strong>Donanım/İşletim sistemi:</strong> %s; %d çekirdek / %d thread; %.1f GB RAM; %s; %s %s;
Python %s.</li>
</ul>""" % (cpu["processor"], cpu["physical_cores"], cpu["logical_cores"],
            env["memory"]["total_gb"], env["gpu"], env["os"]["system"], env["os"]["release"],
            env["python"]["version"]))
    A(table(pk, "Tablo C1. Paket sürümleri.", cls="narrow"))

    dg = d["diag"]
    dg = dg[dg["n_train"] == 119000][["description", "fit_s", "predict_s", "macro_f1",
                                       "n_iter_max", "convergence_warnings"]].sort_values("fit_s")
    dg.columns = ["Varyant (34 sınıf, 119,000 eğitim satırı)", "Fit (s)", "Predict (s)",
                  "Macro F1 (val)", "En fazla iterasyon", "Yakınsama uyarısı"]
    A("<h2>Ek D. SVM formülasyon çalışması (pilot)</h2>")
    A(table(dg, "Tablo D1. Pilottaki SVM varyantları (açıklamalar İngilizce). StandardScaler'lı "
            "baseline LinearSVC: 636 s, macro F1 0.508.", nd=3))

    pe = pd.read_csv(R / ("final_%s" % TAG) / "attack_type__rf__per_class.csv")
    pe["o"] = pe["class"].map(lambda x: (L.STEP_ORDER.index(L.ATTACK_STEPS[x]), x))
    pe = pe.sort_values("o").drop(columns="o")
    pe.insert(1, "category", pe["class"].map(L.ATTACK_STEPS))
    pe.columns = ["Sınıf", "Kategori", "Precision", "Recall", "F1", "Destek"]
    A("<h2 class='pb'>Ek E. Sınıf bazlı sonuçlar, Random Forest, 34 sınıf</h2>")
    A(table(pe, "Tablo E1. Sınıf bazlı precision, recall, F1 ve test desteği (2M örneklem).",
            nd=3, cls="dense"))

    A("""<h2>Kaynakça</h2>
<ol class="refs">
<li>Neto, E. C. P., Dadkhah, S., Ferreira, R., Zohourian, A., Lu, R., Ghorbani, A. A. (2023).
CICIoT2023: A real-time dataset and benchmark for large-scale attacks in IoT environment.
<em>Sensors</em>, 23(13), 5941. https://doi.org/10.3390/s23135941</li>
<li>Pedregosa, F. vd. (2011). Scikit-learn: Machine learning in Python. <em>Journal of Machine
Learning Research</em>, 12, 2825&ndash;2830.</li>
<li>Chen, T., Guestrin, C. (2016). XGBoost: A scalable tree boosting system. <em>Proceedings of the
22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining</em>, 785&ndash;794.</li>
<li>Williams, C. K. I., Seeger, M. (2001). Using the Nystr&ouml;m method to speed up kernel machines.
<em>Advances in Neural Information Processing Systems</em>, 13, 682&ndash;688.</li>
<li>Değiştirilmeden kullanılan kütüphaneler: pandas, NumPy, SciPy, pyarrow, matplotlib, seaborn,
joblib (sürümler Ek C'de). Dışarıdan kod kopyalanmadı; projedeki tüm kod bu ödev için yazıldı.</li>
</ol>""")
    return "\n".join(parts)


def main() -> None:
    d = B.load()
    doc = ("<!doctype html><html lang='tr'><head><meta charset='utf-8'>"
           "<title>Makine Öğrenmesi ile IoT Ağ Saldırısı Tespiti</title>"
           "<style>%s</style></head><body>%s</body></html>" % (B.CSS, build(d)))
    B.OUT.mkdir(exist_ok=True)
    html_path = B.OUT / "report_tr.html"
    html_path.write_text(doc, encoding="utf-8")
    pdf_path = B.OUT / "report_tr.pdf"
    subprocess.run([B.chrome(), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    "--print-to-pdf=%s" % pdf_path, html_path.resolve().as_uri()],
                   check=True, capture_output=True, timeout=300)
    print("wrote", html_path, "and", pdf_path, "(%.1f MB)" % (pdf_path.stat().st_size / 1e6))


if __name__ == "__main__":
    main()
