from fastai.vision.all import *
import gradio as gr

learn = load_learner('model_likehuman.pkl')

categories = ("Gorilla", "Monkey", "Orangutan", "Human")

def classify_image(img):
    pred,idx,probs = learn.predict(img)
    return dict(zip(categories, map(float,probs)))

image = gr.Image()
label = gr.Label()
examples = ["gorilla.jpg", "monkey.png", "nigga.jpg", "orangutan.jpg"]

intc = gr.Interface(fn=classify_image, inputs=image, outputs=label, examples=examples)
intc.launch(inline=False)