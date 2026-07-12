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
| lemma | soz, homonym_index | Faktik (real bosh so'zlar) |
| lemma | turkum | Mualliflar annotatsiyasi (grounded: UzbekPOS/UD) |
| lemma | bogin_soni | Avtomatik hisob (unli tovushlar soni) |
| matn | matn | Mualliflar ijodi (original) |
| token | shakl, lemma_id, matn_id | Mualliflar (original gaplardan) |
| katta_korpus | shakl | Real so'zlar; hajm/chastota sintetik (Zipf, seed=42) |
| talaba, fan, baho | barchasi | **Mualliflar to'qigan ILLYUSTRATIV** biznes sxemasi (1–2-bob ER misoli) — real shaxs EMAS, PII yo'q |
| manba | — | Provenance metama'lumoti |

**talaba/fan/baho haqida.** Bu uch jadval — klassik "Talaba–Fan–Baho" ER
misoli (M:N bog'lanish, `baho` — bog'lanish atributi) real, ishga tushiriladigan
bo'lishi uchun qo'shildi. Ma'lumot butunlay **to'qima/illyustrativ**: ismlar,
shaharlar, baholar hech bir real shaxsga tegishli emas va hech qanday shaxsiy
ma'lumot (PII) o'z ichiga olmaydi. Faqat SQL SELECT/JOIN/agregat demolari uchun.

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
