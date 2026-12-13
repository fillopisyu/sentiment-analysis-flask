# Türkçe Duygu Analizi

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-000000?style=flat-square&logo=flask&logoColor=white)

Türkçe metinlerin olumlu mu olumsuz mu olduğunu tahmin eden bir web uygulaması. Model, Hepsiburada ürün yorumlarıyla (yaklaşık 243 bin yorum) eğitilmiş bir **GRU** ağıdır; **TensorFlow/Keras** ile eğitilip **Flask** ile sunulur. Arayüze yazdığınız metnin duygu skorunu gösterir.

## Kurulum

Gereksinimler: Python 3.9 veya üzeri ve Git.

```bash
git clone https://github.com/fillopisyu/sentiment-analysis-flask.git
cd sentiment-analysis-flask

python -m venv venv
# Windows: venv\Scripts\activate   |   macOS/Linux: source venv/bin/activate

pip install -r requirements.txt
```

## Çalıştırma

Eğitilmiş model `output/` klasöründe hazır geliyor, doğrudan başlatabilirsiniz:

```bash
python app.py
```

Ardından tarayıcıda Flask'ın gösterdiği adrese (varsayılan `http://127.0.0.1:5000/`) gidin.

## Modeli yeniden eğitmek

Modeli farklı parametrelerle eğitmek isterseniz:

```bash
python train_sentiment.py
```

Betik `hepsiburada.csv` dosyasını okur, yeni model, tokenizer ve ayar dosyalarını `output/` klasörüne yazar ve sonunda test doğruluğunu ekrana basar. Kelime sayısı, epoch ve batch boyutu gibi ayarlar betiğin başındadır.

## Proje yapısı

```
app.py              # Flask uygulaması
train_sentiment.py  # Model eğitimi
hepsiburada.csv     # Veri seti (Rating, Review)
output/             # Eğitilmiş model, tokenizer ve ayarlar
templates/          # Web arayüzü
```

## Lisans

MIT
