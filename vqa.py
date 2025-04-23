import cv2  

def ask(latest_frame,scene_desc,ollama):
    BLUE = "\033[94m"
    RESET = "\033[0m"  # Rengi sıfırla
    question = input(f"{BLUE}Ask your question: {RESET}")

    # Frame'i JPEG formatına çevir
    _, buffer = cv2.imencode(".jpg", latest_frame) 
    image_bytes = buffer.tobytes()

    # Ollama'ya metin ve görüntü gönder
    prompt = f"Objects detected: {scene_desc}. {question + " in details"}"
    try:
        response = ollama.generate(
            #model="llava-llama3:latest",
            model="minicpm-v:latest",
            prompt=prompt,
            images=[image_bytes]
        )
        print(response["response"])
    except Exception as e:
        print(f"Ollama error: {e}")