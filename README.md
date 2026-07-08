# Namunaviy o'quv bazasi — «Ma'lumotlar bazasi va Data mining»

Bu — «Ma'lumotlar bazasi va Data mining» darsligining **namunaviy o'quv
bazasi**. Darslikdagi barcha SQL va Python misollari aynan shu baza ustida
ishlaydi. Baza kompyuter lingvistikasi yo'nalishiga moslangan: unda kichik
o'zbek tili lug'ati (lemma), misol matnlar, so'z shakllari (token) va katta
o'quv korpusi bor.

## Tez boshlash (3 qadam)

1. **Yuklab oling:** yuqoridagi yashil **Code → Download ZIP** tugmasi
   (yoki to'g'ridan-to'g'ri [`namuna-baza.db`](namuna-baza.db) faylini oching
   va *Download raw file* tugmasini bosing).
2. **Dastur o'rnating:** [DB Browser for SQLite](https://sqlitebrowser.org/dl/)
   — bepul, Windows/Mac/Linux uchun.
3. **Oching:** DB Browser → *Open Database* → `namuna-baza.db` → *Execute SQL*
   oynasida darslikdagi istalgan so'rovni sinang, masalan:

```sql
SELECT soz, turkum FROM lemma LIMIT 5;
```

## Jadvallar

| Jadval | Mazmuni | Qatorlar |
|---|---|---|
| `kitob` | Izohli lug'at jildlari | 20 |
| `lemma` | Bosh so'zlar (so'z, turkum, bo'g'in soni) | 84 |
| `matn` | Misol gaplar | 8 |
| `token` | Gaplardagi so'z shakllari (lemmaga bog'langan) | 33 |
| `manba` | Ma'lumot manbalari (provenance) | 5 |
| `katta_korpus` | Katta o'quv korpusi — indeks/tezlik mashqlari uchun | 50 000 |

Batafsil: har ma'lumotning kelib chiqishi va litsenziyasi —
[`DATA_SOURCES.md`](DATA_SOURCES.md).

## Qaysi dastur bilan ishlash?

| Bosqich | Dastur | Izoh |
|---|---|---|
| SQL boblari (SELECT, JOIN, indeks, tranzaksiya...) | **DB Browser for SQLite** | Grafik oyna, o'rnatish oson |
| Data mining boblari (Python misollari) | **Python 3** | `sqlite3` moduli Python ichida tayyor — qo'shimcha hech narsa kerak emas |
| Muqobil (ixtiyoriy) | VS Code + SQLite kengaytmasi | Ikkalasini bir joyda qiladi |

Python'dan ulanish namunasi:

```python
import sqlite3

baza = sqlite3.connect("namuna-baza.db")
for qator in baza.execute("SELECT soz, turkum FROM lemma LIMIT 5"):
    print(qator)
```

## Muhim eslatmalar

- **Bemalol tajriba qiling!** Bu sizning shaxsiy nusxangiz — INSERT, UPDATE,
  DELETE qilsangiz ham hech kimga ta'sir qilmaydi. Buzilsa, shu sahifadan
  qaytadan yuklab olasiz.
- O'zgartirish mashqlarini (darslikdagi 6, 8, 9-mavzular) ham to'g'ridan-to'g'ri
  shu nusxada bajarishingiz mumkin.
- `csv/` papkasida xuddi shu jadvallar CSV formatida — Excel'da ochish yoki
  Python/pandas'ga yuklash uchun.

## Litsenziya

Ma'lumotlar **CC BY-SA 4.0** litsenziyasi ostida ([`LICENSE`](LICENSE)).
Manba ko'rsatilgan holda erkin foydalanish, o'zgartirish va tarqatish mumkin.
