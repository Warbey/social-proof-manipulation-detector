import opengradient as og

EMAIL = "ernestamachree4@gmail.com"
PASSWORD = "your_model_hub_password_here"

model_name = "Stunnerr101/social-proof-manipulation-detector"

hub = og.ModelHub(email=EMAIL, password=PASSWORD)

try:
    hub.create_model(model_name, model_desc="Social proof manipulation and fake volume detector")
    print("✅ Repository created (or already exists).")
except Exception as e:
    print("Repository note:", str(e))

hub.upload(model_path="social_proof_manipulation_detector.onnx", 
           model_name=model_name, 
           version="1.0.0")

print("🎉 Social proof manipulation detector uploaded!")
print("Check https://hub.opengradient.ai/")