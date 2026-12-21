# Ma'lumot manbalari va litsenziya (provenance)

Bu hujjat namunaviy o'quv bazasidagi har bir ma'lumotning kelib chiqishini,
litsenziyasini va nima uchun aynan shu tanlanganini bayon qiladi. Maqsad —
ma'lumot ishonchliligi va nashr (GitHub) uchun huquqiy tozalik.

## Ma'lumotning ikki toifasi

### 1. Faktik ma'lumot (real manbadan)
- **Manba:** "O'zbek tilining izohli lug'ati" raqamlashtirish ilovasi ichki bazasi
  (Django + PostgreSQL, loyiha artefakti).
- **Nima olingan:** `lemma.soz` (bosh so'z), `lemma.homonym_index` (homonim
  tartibi), `kitob` jadvali (jild harflari). Bular faktik: ular real lug'atda
  mavjud so'zlar va jild tuzilmasi.
- **Nima OLINMAGAN (ataylab):** lug'at ta'riflari, etimologiya matni,
  skanerlangan sahifalar OCR matni (bular mualliflik huquqi bilan himoyalangan),
  shuningdek foydalanuvchilar, parollar, API tokenlar va sessiya ma'lumoti (PII/
  maxfiy). Bosh so'zlardan faqat kichik, tanlab olingan namuna (~25 ta keng
  tarqalgan so'z) ishlatilgan — to'liq ro'yxat emas.

### 2. Mualliflar annotatsiyasi / ijodi (ochiq)
- **`lemma.turkum` (so'z turkumi)** va **`lemma.bogin_soni` (bo'g'in soni)** —
  darslik mualliflari tomonidan qo'shilgan. So'z turkumlari quyidagi ochiq
  grounding manbalariga tayanadi:
  - UzbekPOS (Sharipov va b., Data in Brief 2026) — CC BY;
  - Universal Dependencies (UD_Uzbek-UT) — CC BY-SA 4.0;
  - UzbekTagger (arXiv:2301.12711).
- **`matn` (misol gaplar)** — mualliflar tomonidan yozilgan original, sodda
  gaplar (birorta manbadan ko'chirilmagan).
- **`token`** — shu original gaplarning so'z shakllari, lemmaga bog'langan.

## Jadvallar bo'yicha xulosa

| Jadval | Ustun | Manba |
|---|---|---|
| kitob | harf | Faktik (izohli lug'at jildlari) |
| lemma | soz, homonym_index | Faktik (real bosh so'zlar — backup'da tasdiqlangan) |
| lemma | turkum (ot/sifat/son/olmosh) | Mualliflar annotatsiyasi (shubhasiz so'zlar; grounded: UzbekPOS/UD) |
| lemma | turkum (fe'l) | Real bosh so'zlardan `-moq` derivatsion qo'shimchali (morfologik jihatdan aniq fe'l) avtomat ajratilgan |
| lemma | bogin_soni | Avtomatik hisob (unli tovushlar soni) |
| matn | matn (original) | Mualliflar ijodi (8 sodda gap) |
| matn | matn (real) | **UD_Uzbek-UT** dan 24 real gap (quyida atributsiya) |
| token | shakl, lemma_id, matn_id | Mualliflar (original) + UD (POS import qilinmagan, faqat grounded lemmaga bog'langan) |
| katta_korpus | shakl | Real so'zlar; hajm/chastota sintetik (Zipf, seed=42) |
| talaba, fan, baho | barchasi | **Mualliflar to'qigan ILLYUSTRATIV** biznes sxemasi (1–2-bob ER misoli) — real shaxs EMAS, PII yo'q |
| manba | — | Provenance metama'lumoti |

**talaba/fan/baho haqida.** Bu uch jadval — klassik "Talaba–Fan–Baho" ER
misoli (M:N bog'lanish, `baho` — bog'lanish atributi) real, ishga tushiriladigan
bo'lishi uchun qo'shildi. Ma'lumot butunlay **to'qima/illyustrativ**: ismlar,
shaharlar, baholar hech bir real shaxsga tegishli emas va hech qanday shaxsiy
ma'lumot (PII) o'z ichiga olmaydi. Faqat SQL SELECT/JOIN/agregat demolari uchun.

**UD_Uzbek-UT atributsiyasi (CC BY-SA 4.0).** `matn` jadvalidagi 24 real gap
Universal Dependencies loyihasining o'zbek treebankidan olingan:

- Manba: **UD_Uzbek-UT** — https://github.com/UniversalDependencies/UD_Uzbek-UT
- Litsenziya: **Creative Commons Attribution-ShareAlike 4.0 (CC BY-SA 4.0)** —
  ushbu bazaning litsenziyasi bilan mos.
- Iqtibos: UD_Uzbek-UT, *Proceedings of RESOURCEFUL-2025*
  (https://aclanthology.org/2025.resourceful-1.1/).
- **Faqat gap MATNI olingan** (500 dan 24 neytral, sodda gap tanlangan); UD ning
  POS/bog'lanish annotatsiyasi import qilinmagan — tokenlar faqat bizning grounded
  lemma jadvalimizga bog'langan. Apostrof `'` ga normallashtirilgan.

## `maqollar.csv` (o'zbek maqollari)

- **Manba:** UzbekProverbs-8.5K, Hugging Face, `ruhilloalaev/proverb_Uzbek` —
  https://huggingface.co/datasets/ruhilloalaev/proverb_Uzbek
- **Litsenziya:** Creative Commons Attribution 4.0 (CC BY 4.0), to'plam egasi ko'rsatgan.
- **Versiya:** `6a4d38ded2d0b0605e59a248fa5ffbd3130331b9` (2026-03-19), asl faylning SHA-256
  yig'indisi `09f90edb075dc6c02c5ac9bf30f9d832c5d44e570fcdc370ff459dced584b1e6`. Manba keyin
  o'zgarsa ham, darslikdagi natijalar shu nusxada takrorlanadi.
- **O'zgartirishlar:** 8514 yozuvdan 4031 tasi qoldirilgan: ta'limiy mavzudagi 36 guruh, 3–12
  so'zli maqollar, takrorsiz, nojo'ya va kamsituvchi so'zlarsiz. Tutuq belgisi bir xillashtirilgan,
  qo'shtirnoqlar olib tashlangan. Ma'no izohlari olinmagan.
- **Ustunlar:** `manba_id` (asl to'plamdagi raqam), `guruh`, `maqol`.

## Ishonchlilik kafolati (avtomatik tekshiruv)

`build_db.py` har bir bosh so'zning real izohli lug'at bazasida (33 690 noyob
bosh so'z) MAVJUDLIGINI tekshiradi; topilmagan so'z avtomatik tashlab
yuboriladi. Masalan, tekshiruvda "oila" topilmagani uchun bazaga kiritilmadi.
Shu tariqa `lemma.soz` dagi har bir so'z — real, tasdiqlangan o'zbek so'zi.

`katta_korpus` jadvalidagi qiymatlar ham shu tasdiqlangan real so'zlardan
olingan; faqat ularning takrorlanish soni (hajmi) tezlik namoyishi uchun
sun'iy taqsimlangan — bu jadval til fakti sifatida emas, faqat indeks/
optimizatsiya samaradorligini ko'rsatuvchi o'lchov vositasi sifatida ishlatiladi.

## Litsenziya

Ushbu namunaviy baza **Creative Commons Attribution-ShareAlike 4.0 (CC BY-SA 4.0)**
litsenziyasi ostida tarqatiladi (`LICENSE` fayliga qarang). Sabab: grounding
manbalardan biri (UD, UzWordnet) CC BY-SA bo'lgani uchun share-alike shart
qo'llaniladi.

## Nashr (GitHub) uchun tekshiruv ro'yxati

- [x] Mualliflik huquqli ta'rif/OCR matni yo'q
- [x] Shaxsiy ma'lumot (email, ism) yo'q
- [x] Parol, token, sessiya yo'q
- [x] Bosh so'zlar — faqat kichik namuna (to'liq lug'at ro'yxati emas)
- [x] Har ma'lumot toifasi uchun manba va litsenziya hujjatlashtirilgan
