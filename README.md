# Namunaviy o'quv bazasi va darsliklar materiallari

Bu sahifada kompyuter lingvistikasi magistrantlari uchun tayyorlangan
darsliklarning ochiq materiallari joylashgan. Har bir darslikning o'z papkasi
bor, namunaviy o'quv bazasi esa barcha darsliklar uchun umumiy.

| Darslik | Papka | Mazmuni |
|---|---|---|
| «Ma'lumotlar bazasi va Data mining» | [`malumotlar-bazasi/`](malumotlar-bazasi/) | Baza bilan ishlash dasturlari va yo'riqnoma |
| «Generativ algoritmlar» | [`generativ-algoritmlar/`](generativ-algoritmlar/) | Amaliy mashg'ulotlarning Google Colab fayllari |

Bazada kichik o'zbek tili lug'ati (lemma), misol matnlar, so'z shakllari
(token) va katta o'quv korpusi bor.

## Tez boshlash

1. **Bazani yuklab olish.** [`namuna-baza.db`](namuna-baza.db) fayli ochiladi va
   *Download raw file* tugmasi bosiladi. Butun to'plamni yuklash uchun yashil
   **Code → Download ZIP** tugmasidan foydalaniladi.
2. **Dastur o'rnatish.** [DB Browser for SQLite](https://sqlitebrowser.org/dl/)
   bepul tarqatiladi va Windows, macOS hamda Linux tizimlarida ishlaydi.
3. **Bazani ochish.** DB Browser dasturida *Open Database* buyrug'i bilan
   `namuna-baza.db` tanlanadi va *Execute SQL* oynasida so'rov bajariladi:

```sql
SELECT soz, turkum FROM lemma LIMIT 5;
```

## Jadvallar

| Jadval | Mazmuni | Qatorlar |
|---|---|---|
| `kitob` | Izohli lug'at jildlari | 26 |
| `lemma` | Bosh so'zlar (so'z, turkum, bo'g'in soni) | 224 |
| `matn` | Misol gaplar | 32 |
| `token` | Gaplardagi so'z shakllari (lemmaga bog'langan) | 188 |
| `manba` | Ma'lumot manbalari | 7 |
| `katta_korpus` | Katta o'quv korpusi, indeks va tezlik mashqlari uchun | 50 000 |
| `talaba` | Talabalar (o'quv misoli) | 8 |
| `fan` | Fanlar (o'quv misoli) | 5 |
| `baho` | Talabalarning fanlardan baholari (o'quv misoli) | 19 |

`csv/` papkasida shu jadvallar CSV formatida berilgan, ularni Excel yoki pandas
yordamida ochish mumkin. Har bir ma'lumotning kelib chiqishi
[`DATA_SOURCES.md`](DATA_SOURCES.md) faylida ko'rsatilgan.

## Litsenziya

Ma'lumotlar **CC BY-SA 4.0** litsenziyasi ostida tarqatiladi ([`LICENSE`](LICENSE)).
Manba ko'rsatilgan holda erkin foydalanish, o'zgartirish va tarqatish mumkin.
