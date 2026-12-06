import telebot
import numpy as np
import tensorflow as tf
from PIL import Image
import io

BOT_TOKEN = "SIZIN_BOT_TOKENINIZ"
bot = telebot.TeleBot(BOT_TOKEN)
model = tf.keras.models.load_model('road_sign_model.h5')

class_names = ['crosswalk', 'speedlimit', 'stop', 'trafficlight']

sign_descriptions = {
    'crosswalk': (
        "🚶‍♂️ **Belgi:** Piyadalar ótiw ornı (Crosswalk)\n"
        "📌 **Waziypası:** Alda piyadalar ótiw jolı bar ekenin bildiredi. Aydawshı tezlikti tómenletiwi hám piyadalarǵa jol beriwi shárt."
    ),
    'speedlimit': (
        "⛔ **Belgi:** Tezlikti sheklew (Speed Limit)\n"
        "📌 **Waziypası:** Usı jol bóleginde kórsetilgen maksimal tezlikten asıp háreketleniwdi qadaǵan etedi."
    ),
    'stop': (
        "🛑 **Belgi:** Toqtawsız háreketleniw qadaǵan (STOP)\n"
        "📌 **Waziypası:** Aydawshı toqtaw sızıǵı aldında tolıq toqtawı hám qáwipsizlikke isenim payda etkennen keyin ǵana júriwi shárt."
    ),
    'trafficlight': (
        "🚦 **Belgi:** Svetofor tártibine salıw (Traffic Light)\n"
        "📌 **Waziypası:** Alda háreket svetofor arqalı basqarılatuǵın kóshe kesilispesi yamasa ótiw ornı bar ekenin eskertedi."
    )
}

@bot.message_handler(commands=['start'])
def send_welcome(message):
    bot.reply_to(message, "Assalawma aleykum! Jol belgisiniń súwretin jiberiń, men onıń atın hám waziypasın aytıp beremen.")

@bot.message_handler(content_types=['photo'])
def handle_photo(message):
    file_info = bot.get_file(message.photo[-1].file_id)
    downloaded_file = bot.download_file(file_info.file_path)

    image = Image.open(io.BytesIO(downloaded_file)).convert('RGB').resize((128, 128))
    img_array = np.expand_dims(np.array(image), axis=0)

    predictions = model.predict(img_array)
    idx = np.argmax(predictions[0])
    label = class_names[idx]

    desc = sign_descriptions.get(label, f"Belgi: {label}")
    bot.reply_to(message, desc, parse_mode="Markdown")

if __name__ == '__main__':
    print("Bot iske tústi! Telegramnan súwret jiberip tekseriń...")
    bot.infinity_polling()
