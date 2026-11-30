"""Turkish version of report_text.DISCUSSION (for report_tr.pdf).

Same numbers as the English text; keep the two in sync when either changes.
Decimal separator: point, as in the tables.
"""

DISCUSSION = [
    ("Her görevde en iyi model hangisi? Üç görevde de aynı model mi en iyi?",
     """2M kayıtlık örneklemde binary görevde (F1 0.9984) ve beş sınıflı görevde (macro F1
0.8751) en iyi test skorunu **XGBoost**, 34 sınıflı görevde ise **Random Forest** (macro F1
0.9002; XGBoost 0.8835) veriyor. Yani en iyi model üç hedefte aynı değil; ancak iki ağaç
topluluğu (ensemble) her görevde ilk iki sırayı paylaşıyor ve aralarındaki fark küçük:
binary görevde XGBoost, Random Forest ve Decision Tree birbirinden en fazla 0.0013 F1
uzaklıkta, *validation* setinde ise Random Forest hafifçe önde (0.9936 ve 0.9933). Bu
büyüklükteki farklar örnekleme gürültüsü içinde kalır ve bir sıralama olarak okunmamalıdır.
Sağlam olan bulgu, ağaç tabanlı modellerle mesafe/çekirdek tabanlı modeller arasındaki
farktır: 34 sınıflı görevde KNN 0.72, iki SVM ise yaklaşık 0.60 macro F1'de kalıyor."""),

    ("Hedef ayrıntılandıkça performans nasıl değişiyor? Farklı hedef tanımlarındaki metrik "
     "değerleri neden aynı tahmin problemini temsil etmiyor?",
     """Hedef inceldikçe skorlar düşüyor: en iyi model binary görevde F1 0.998, beş kategoride
macro F1 0.875 ve 34 türde 0.900'e ulaşıyor (Random Forest; XGBoost için 0.875 -> 0.884,
SVM'ler için 0.55-0.64 -> 0.59-0.60). Bu sayılar hedefler arasında birkaç nedenle
karşılaştırılamaz. (i) Farklı metriklerdir: binary F1 yalnızca Attack sınıfı için
hesaplanır, çok sınıflı skorlar ise 5 ya da 34 sınıf üzerinden ağırlıksız ortalamadır.
(ii) Sınıf dengesi farklıdır: test setindeki kayıtların %97.6'sı saldırıdır, bu yüzden
1'e yakın bir binary F1'e ulaşmak kolaydır; macro ortalama ise 50 kayıtlık `persistence`
kategorisine (yalnızca `backdoor_malware`) 574,550 kayıtlık `action` kategorisiyle aynı
ağırlığı verir. (iii) Hata kümeleri farklıdır: iki keşif (reconnaissance) taraması
arasındaki bir 34 sınıf hatası beş sınıflı görevde hata bile değildir; binary görev ise
saldırı türleri arasındaki tüm karışıklıkları yok sayar. (iv) Kategori etiketleri bu ödev
için elle yapılmış bir gruplamadır, trafiğin bir özelliği değildir; bu yüzden bir kategori
davranışça farklı saldırıları bir araya getirebilir (`infection` hem web saldırılarını hem
spoofing'i içerir). Bu nedenle 34 sınıf macro F1 beş sınıflıyı geçebilir bile (Random
Forest 0.900 ve 0.865): beş sınıflı ortalama iki zor kategorinin (`benign` recall 0.85,
`persistence` recall 0.58) etkisi altındadır, 34 sınıflı ortalamayı ise neredeyse
kusursuz ayrılan çok sayıdaki DDoS/DoS/Mirai sınıfı yukarı çeker."""),

    ("Görev 3'te en sık karışan saldırı türleri hangileri? Bu karışıklıklar beş kategoride "
     "ortadan kalkıyor mu?",
     """Kayıt sayısına göre (Random Forest, 2M test seti) en büyük karışıklıklar
`benign` -> `recon-osscan` (677), `benign` -> `dns_spoofing` (390),
`benign` -> `recon-portscan` (250), `mitm-arpspoofing` -> `dns_spoofing` (216) ve
`recon-osscan` ile `recon-portscan` arasındaki iki yön (136 ve 106). Gerçek sınıfın
büyüklüğüne oranla en çok etkilenenler nadir web ve zararlı yazılım saldırılarıdır:
`sqlinjection` -> `recon-portscan` (test kayıtlarının %21'i), `commandinjection` ->
`recon-hostdiscovery` (%17), `uploading_attack` (%14), `browserhijacking` (%13) ve
`backdoor_malware` (%12) -> `recon-hostdiscovery`. XGBoost'ta da aynı çiftler görülüyor.
Random Forest'ın 34 sınıftaki tüm hatalarının yalnızca **%25**'i (XGBoost %27) aynı
kategori içinde kalıyor; bunlar türler gruplandığında ortadan kalkar (örneğin
`recon-osscan` <-> `recon-portscan`, `mitm-arpspoofing` -> `dns_spoofing`). Geri kalan
dörtte üç kategori sınırını aşıyor ve gruplamadan sonra da sürüyor: ayrı eğitilmiş beş
sınıflı Random Forest, benign kayıtların %9.5'ini reconnaissance, %5.5'ini infection
olarak, `persistence` kayıtlarının %30'unu ise infection olarak etiketlemeye devam ediyor.
34 sınıf tahminlerini kategorilere indirgemek de aynı tabloyu veriyor (benign recall
0.885, persistence 0.62). Dolayısıyla gruplama benzer taramalar arasındaki ince
karışıklıkları gideriyor, ancak düşük hacimli keşif, spoofing ve web saldırısı akışlarının
benign trafiğe benzemesi şeklindeki asıl sorunu çözmüyor."""),

    ("Özellik ölçekleme KNN ve SVM'i nasıl etkiliyor?",
     """Tüm özellikler negatif olmayan değerler alıyor ve sağa çok çarpık (çarpıklık 345'e
kadar, `header_length` 9.8e6'ya kadar); ham aralıkları yedi büyüklük mertebesine kadar
farklı. Pilot validation setinde (34 sınıf macro F1) ölçeksiz RBF SVC 0.012'ye çöküyor:
`gamma="scale"` ile çekirdek birkaç çok geniş aralıklı sütunun etkisine giriyor.
StandardScaler ile 0.566, işaretli log1p + StandardScaler ile 0.628'e ulaşıyor.
LinearSVC'de ölçekleme aynı zamanda bir *maliyet* meselesi: StandardScaler ile primal
çözücü binlerce iterasyon gerektirdi (119,000 satır için 636 s), QuantileTransformer ile
43 iterasyon (31 s) ve daha yüksek macro F1 (0.508 -> 0.678); çünkü quantile dönüşümü
problemi kötü koşullu (ill-conditioned) yapan uç değerleri ortadan kaldırıyor. KNN farklı
davranıyor: en iyi sonucu *ölçeksiz* veriyor (34 sınıf validation macro F1 0.774;
Standard 0.683, log1p 0.666, Quantile 0.725) ve ölçeksiz referans model bu üstünlüğünü
test setinde de koruyor (1M örneklem, 34 sınıf: 0.743 ve 0.706; 2.75 saatlik KNN
tahmininden kaçınmak için referans 2M'de tekrarlanmadı). Yorumumuz, test edilmiş bir iddia
değil: ham birimlerde mesafeyi birkaç geniş aralıklı ve ayırt edici sütun belirliyor, bu da
örtük bir özellik ağırlıklandırması gibi çalışıyor; herhangi bir ölçekleyici ise 12'si
neredeyse sabit olmak üzere 46 sütunun hepsine eşit ağırlık veriyor. Ödev KNN ve SVM için
ölçekleme istediğinden nihai pipeline'larda her model ailesinin en iyi *ölçekli* seçeneği
kullanıldı (KNN ve LinearSVC: Quantile, RBF SVC: log1p + Standard); hepsi yalnızca eğitim
satırlarına fit edildi."""),

    ("Hiperparametre seçimleri overfitting'i, genellemeyi ve hesaplama maliyetini nasıl "
     "etkiliyor?",
     """Pilot üzerindeki karmaşıklık taramaları (Şekil 8) bilinen örüntüleri gösteriyor. Derinlik
sınırı olmayan bir Decision Tree eğitim satırlarına kusursuz uyuyor (macro F1 1.000, 8,512
yaprak), validation ise 0.868'de kalıyor; 16 derinliğe kadar iki eğri çakışıyor
(overfitting yok, ancak underfitting var: 0.73). k = 1 olan KNN eğitim setini ezberliyor
(1.000); daha büyük k bu açığı kapatıyor ama nadir sınıfların recall'u pahasına
(validation k = 1'de 0.728 -> k = 51'de 0.683). RBF SVC'de daha büyük `gamma` çekirdeği
daha yerel yapıyor: eğitim macro F1 0.65'ten 0.96'ya çıkarken validation gamma = 0.05'te
tepe yapıyor (0.664) ve gamma = 5'te 0.55'e düşüyor. Validation'daki (2M) ayar kazançları,
varsayılan ayarları optimumdan uzak olan modellerde en büyüktü: RBF SVC +0.045 (34 sınıf),
Random Forest +0.046, KNN +0.014; Decision Tree ve LinearSVC'nin varsayılanları zaten
optimaldi (kazanç <= 0.003). Maliyet karmaşıklığı izliyor: aynı 300,000 ayar satırında
seçilen Random Forest (300 ağaç, `max_features=0.5`) 103 s'de eğitilirken 100 ağaçlı `sqrt`
baseline 11 s sürüyor (9 kat maliyete +0.046 macro F1); tüm 1.19M eğitim satırıyla yeniden
eğitimi 582 s sürüyor. Derinliği 10 olan 500 boosting turu XGBoost'a 150 s'ye mal oluyor;
LinearSVC'de daha küçük `C` (daha güçlü düzenlileştirme) daha hızlı yakınsıyor (1.19M
satırda C = 0.01'de 291 s, C = 100'de 375 s). KNN'de maliyetin tamamı tahmin anında ve
eğitim setiyle birlikte büyüyor (2M'de kayıt başına 3.6 ms). Bu veri setinde en ifade gücü
yüksek ayarlar (sınırsız derinlik, çok sayıda ağaç) validation'da yine de en iyi genelliyor,
çünkü sınıfların çoğu özelliklerin neredeyse deterministik bir fonksiyonu; overfitting'in
bedeli daha düşük validation skoru olarak değil, model boyutu ve süre olarak ortaya
çıkıyor."""),

    ("Macro F1 ve weighted F1 azınlık sınıfların performansı hakkında ne söylüyor?",
     """Weighted F1, sınıf bazlı F1'leri sınıfın destek (support) sayısıyla ağırlıklandırarak
ortalar; bu yüzden beş sınıflı test kayıtlarının %95.8'ini oluşturan `action` kategorisinin
(her modelin neredeyse kusursuz ayırdığı DDoS, DoS ve Mirai flood'ları) etkisi altındadır.
Sonuç olarak beş sınıflı görevde weighted F1 *her* modelde 0.98 ile 0.996 arasında;
macro F1'i yalnızca 0.545 olan LinearSVC dahil (fark 0.436). Macro F1 her sınıfa eşit
ağırlık verir ve bu yüzden nadir sınıfları görünür kılar: 34 sınıflı görevde en nadir yedi
sınıf (750-3,485 eğitim satırı, 50-75 test satırı) Random Forest ile 0.68-0.78, Decision
Tree ile 0.50-0.57, KNN ile 0.12-0.38, iki SVM ile 0.12'nin altında F1 alıyor
(`uploading_attack` 0.008 ve 0.000). Accuracy de bunu aynı şekilde gizliyor (LinearSVC için
34 sınıf accuracy 0.946). Weighted ile macro arasındaki fark, bir modelin sık sınıflara ne
kadar dayandığının kısa bir göstergesidir; en küçük Random Forest'ta (34 sınıfta 0.094), en
büyük SVM'lerde (0.26-0.44). İki uyarı: 50 test kaydı üzerindeki sınıf bazlı F1 gürültülüdür
(bir kayıt = 2 recall puanı); ayrıca eğitim seti sınıf başına üst sınırla (cap)
oluşturulurken test seti doğal karışımı korur, bu yüzden nadir sınıflardaki precision,
modelin eğitimde gördüğünden çok daha fazla negatife karşı ölçülür."""),

    ("Her görevde tahmin performansı ile çıkarım (inference) süresi arasındaki en iyi dengeyi "
     "hangi model sunuyor?",
     """2M test setinde kayıt başına tahmin süresi (tek batch, pipeline dahil, 8 CPU worker ya da
XGBoost için GPU): ağaç modelleri 0.0004-0.012 ms, LinearSVC 0.004-0.006 ms, RBF SVC
0.2-0.8 ms ve KNN 3.6-4.7 ms gerektiriyor. Pareto cephesinde (hem daha hızlı hem daha iyi
başka bir model olmayan) şunlar yer alıyor: binary - yalnızca XGBoost (en iyi F1 ve
0.0009 ms); beş sınıf - XGBoost (0.875, 0.0013 ms) ve Decision Tree (0.810, 0.0004 ms);
34 sınıf - Random Forest (0.900, 0.012 ms), XGBoost (0.884, 0.006 ms) ve Decision Tree
(0.840, 0.0005 ms). Genel olarak en iyi uzlaşma XGBoost: 34 sınıfta en iyi modelin 0.017
macro F1 gerisinde, ama Random Forest'ın yarı gecikmesi ve dörtte bir eğitim süresiyle.
Gecikme ya da model şeffaflığı öncelikliyse tek bir Decision Tree tercih edilir. KNN ve RBF
SVC her görevde domine ediliyor: iki ila dört büyüklük mertebesi daha yavaş ve daha az
isabetliler."""),

    ("Rastgele satır bazlı bölümleme ağ trafiği için hangi sınırlılıkları getiriyor? Cihaz, "
     "oturum, capture ya da zaman bazlı değerlendirme neden daha güçlü bir test olurdu?",
     """Verilen train/test ayrımı ve bizim validation ayrımımız tekil akış kayıtları düzeyinde
rastgeledir. Bu nedenle aynı capture'a, saldırı çalıştırmasına, oturuma ve cihaza ait
kayıtlar iki tarafta da yer alır. Bölümler arasındaki birebir aynı kayıtları çıkardık (11
test satırı), ancak neredeyse aynı kayıtlar duruyor: bir flood'un ardışık pencereleri
istatistiklerinde yalnızca hafifçe farklılaşır; dolayısıyla test seti büyük ölçüde yeni bir
çalıştırmanın, yeni bir cihazın ya da yeni bir ağın tespitini değil, modelin zaten gördüğü
saldırı çalıştırmaları içindeki *interpolasyonu* ölçer. `iat`, `rate` veya `header_length`
gibi özellikler ayrıca saldırı davranışından çok capture'a özgü koşulları (test ortamı
zamanlaması, bağlantı hızı) kodlayabilir. Bu yüzden burada raporlanan skorlar iyimser üst
sınırlardır. Daha güçlü protokoller grupların tamamını dışarıda tutardı: **capture bazlı**
(bir pcap dosyasının tüm akışları tek bir bölümde), **oturum/akış bazlı** (bir bağlantının
tüm pencereleri birlikte), **cihaz bazlı** (leave-devices-out; eğitimde hiç görülmemiş IoT
cihazları üzerinde test) ve **zaman bazlı** (eski capture'larla eğitim, yenilerle test; bu
aynı zamanda kavram kaymasını (concept drift) da ortaya çıkarır). Bunlar sağlanan CSV
dosyalarında bulunmayan grup ya da zaman damgası bilgisi gerektirir; bu bilgi olsaydı
stratified rastgele bölmenin yerini `GroupKFold` ya da ileriye doğru zincirlenen
(forward-chaining) bir bölme alırdı. Kendi örneklememiz bir sınırlılık daha ekliyor: eğitim,
train bölümünün %4.3'ünü oluşturan sınıf üst sınırlı bir alt kümeyi kullanıyor (nadir
sınıflar tam, sık sınıflar sınırlı); dolayısıyla sonuçlar yeniden dengelenmiş bir örneklemle
eğitilmiş ve doğal sınıf karışımı üzerinde değerlendirilmiş modelleri tanımlar."""),
]
