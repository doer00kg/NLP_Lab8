import os
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration
from googletrans import Translator
from gtts import gTTS
from playsound import playsound

#завантаження ai моделі
print("Loading AI model...")

processor = BlipProcessor.from_pretrained(
    "Salesforce/blip-image-captioning-large"
)

model = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-large"
)

translator = Translator()

#пошук зображень
SUPPORTED_FORMATS = ('.png', '.jpg', '.jpeg', '.bmp')

image_files = [
    file for file in os.listdir()
    if file.lower().endswith(SUPPORTED_FORMATS)
]

#перевірка зображень
if len(image_files) == 0:
    print("\nNo medical images found in Lab_8 folder.")
    print("Add an image and run the script again.")
    exit()

elif len(image_files) == 1:
    selected_image = image_files[0]
    print(f"\nFound image: {selected_image}")

else:
    print("\nAvailable images:\n")

    for index, image_name in enumerate(image_files, start=1):
        print(f"{index}. {image_name}")

    while True:
        try:
            choice = int(input("\nChoose image number: "))

            if 1 <= choice <= len(image_files):
                selected_image = image_files[choice - 1]
                break
            else:
                print("Invalid number.")

        except ValueError:
            print("Enter a valid number.")

#відкриття зображення
print(f"\nOpening: {selected_image}")

image = Image.open(selected_image).convert("RGB")

#аналіз зображення
print("\nAnalyzing medical image...")

inputs = processor(image, return_tensors="pt")

output = model.generate(**inputs)

english_description = processor.decode(
    output[0],
    skip_special_tokens=True
)

#переклад українською
ukrainian_description = translator.translate(
    english_description,
    src='en',
    dest='uk'
).text

#результат
print("\nResult")

print("\nEnglish description:")
print(english_description)

print("\nУкраїнський опис:")
print(ukrainian_description)

#озвучення
print("\nPlaying voice description...")

english_tts = gTTS(
    text=english_description,
    lang='en'
)

english_tts.save("english.mp3")

playsound("english.mp3")

ukrainian_tts = gTTS(
    text=ukrainian_description,
    lang='uk'
)

ukrainian_tts.save("ukrainian.mp3")

playsound("ukrainian.mp3")

print("\nDone.")
