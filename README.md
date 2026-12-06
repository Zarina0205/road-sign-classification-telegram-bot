# 🚦 Road Sign Classification & Telegram Bot

Bul joybar jasalma intellekt (Convolutional Neural Network — **MobileNetV2**) járdeminde jol belgilerin súwretler arqalı klassifikaciyalaw hám nátiyjeni **Telegram Bot** arqalı paydalanıwshıǵa qaytarıw ushın islep shıǵılǵan.

## 📊 Dataset hám Klasslar
- **Dataset:** Road Sign Detection (877 súwret, XML annotaciyalardan kesip alınǵan **1 244** obyekt).
- **Klasslar (4):**
  1. `crosswalk` — Piyadalar ótiw ornı
  2. `speedlimit` — Tezlikti sheklew belgisi
  3. `stop` — Toqtawsız háreketleniw qadaǵan (STOP)
  4. `trafficlight` — Svetofor tártibine salıw belgisi

## 🧠 Model Arxitekturası hám Nátiyje
- **Usıl:** Transfer Learning (`MobileNetV2` + `GlobalAveragePooling2D` + `Dense(128)` + `Dropout(0.3)` + `Dense(4, Softmax)`)
- **Oqıtıw (15 epoxa):** Train Accuracy — **99.30%**, Validation Accuracy — **97.58%**

## 🤖 Telegram Bot
Paydalanıwshı botqa jol belgisiniń súwretin jibergende, model súwretti analizlep belginiń atın hám jol háreketi qaǵıydalarındaǵı waziypasın qaytaradı.

## 🛠 Texnologiyalar
- Python, TensorFlow / Keras
- Google Colab (T4 GPU)
- pyTelegramBotAPI
