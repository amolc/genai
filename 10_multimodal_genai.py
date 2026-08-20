"""
Module 10: Multimodal Generative AI: Vision & Audio
====================================================

What is Multimodal AI?
----------------------
Multimodal AI models can understand and generate content across multiple
modalities: text, images, audio, and video. Examples:
- **GPT-4o / GPT-4V**: Text + images in/out
- **DALL-E 3, Stable Diffusion, Midjourney**: Text-to-image generation
- **Whisper**: Speech-to-text
- **ElevenLabs**: Text-to-speech
- **Sora**: Text-to-video
- **CLIP**: Image-text similarity (embeddings for both)

Key Architectures
-----------------
1. **Vision-Language Models (VLMs)**: A vision encoder (e.g., ViT) extracts
   image features, which are projected into the LLM's embedding space via a
   connector (e.g., a linear layer or Q-Former). The LLM then generates text
   conditioned on the image.

2. **Diffusion Models**: Used for image/video generation. Gradually add noise
   to training data, then learn to reverse the process. Text conditioning via
   cross-attention with a text encoder (e.g., CLIP, T5).

3. **Speech Models**: Audio is converted to spectrograms or mel-frequency
   cepstral coefficients (MFCCs), then processed by a transformer encoder.

Image Processing Pipeline
-------------------------
1. Divide image into patches (e.g., 16x16 pixels)
2. Flatten each patch into a vector
3. Project patches to embedding dimension
4. Add positional embeddings
5. Process with a transformer encoder (Vision Transformer / ViT)

Diffusion Process (Image Generation)
-------------------------------------
1. **Forward Process**: Add Gaussian noise to an image over T steps
2. **Reverse Process**: Learn to denoise step by step, starting from pure noise
3. **Conditioning**: Use text embeddings to guide the denoising direction

"""

import base64
import io
import math
import random
from typing import Any


# ---------------------------------------------------------------------------
# Image representation
# ---------------------------------------------------------------------------

class Image:
    """Simulated image representation.

    In practice, images are numpy arrays of shape (H, W, C) with values [0, 255].
    """

    def __init__(self, width: int = 224, height: int = 224, channels: int = 3):
        self.width = width
        self.height = height
        self.channels = channels
        # Simulate pixel data as a flat list
        self.pixels = [random.randint(0, 255) for _ in range(width * height * channels)]

    def to_patches(self, patch_size: int = 16) -> list[list[float]]:
        """Divide image into patches (like ViT)."""
        patches = []
        for y in range(0, self.height, patch_size):
            for x in range(0, self.width, patch_size):
                patch = []
                for dy in range(patch_size):
                    for dx in range(patch_size):
                        for c in range(self.channels):
                            idx = ((y + dy) * self.width + (x + dx)) * self.channels + c
                            if idx < len(self.pixels):
                                patch.append(self.pixels[idx] / 255.0)
                patches.append(patch)
        return patches


# ---------------------------------------------------------------------------
# CLIP-style image encoder (simulated)
# ---------------------------------------------------------------------------

class ImageEncoder:
    """Simulate a vision encoder (like ViT) that produces image embeddings."""

    def __init__(self, embedding_dim: int = 512):
        self.embedding_dim = embedding_dim

    def encode(self, image: Image) -> list[float]:
        """Encode an image into an embedding vector."""
        random.seed(hash(str(image.pixels[:100])) % (2**31))
        vec = [random.uniform(-1, 1) for _ in range(self.embedding_dim)]
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec]


# ---------------------------------------------------------------------------
# Text encoder (for multimodal comparison)
# ---------------------------------------------------------------------------

class TextEncoder:
    """Simulate a text encoder that produces text embeddings."""

    def __init__(self, embedding_dim: int = 512):
        self.embedding_dim = embedding_dim

    def encode(self, text: str) -> list[float]:
        """Encode text into an embedding vector."""
        random.seed(hash(text) % (2**31))
        vec = [random.uniform(-1, 1) for _ in range(self.embedding_dim)]
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec]


# ---------------------------------------------------------------------------
# CLIP model (image-text similarity)
# ---------------------------------------------------------------------------

class CLIPModel:
    """Simulated CLIP: Contrastive Language-Image Pre-training.

    CLIP learns joint embeddings for images and text in the same space.
    """

    def __init__(self):
        self.image_encoder = ImageEncoder(embedding_dim=512)
        self.text_encoder = TextEncoder(embedding_dim=512)

    def similarity(self, image: Image, text: str) -> float:
        """Compute cosine similarity between an image and text."""
        img_emb = self.image_encoder.encode(image)
        text_emb = self.text_encoder.encode(text)
        dot = sum(a * b for a, b in zip(img_emb, text_emb))
        return dot  # already normalized

    def zero_shot_classify(
        self, image: Image, class_names: list[str]
    ) -> dict[str, float]:
        """Classify an image into one of the given class names."""
        scores = {}
        for name in class_names:
            scores[name] = self.similarity(image, f"a photo of a {name}")
        # Softmax
        exp_scores = {k: math.exp(v) for k, v in scores.items()}
        total = sum(exp_scores.values())
        return {k: v / total for k, v in exp_scores.items()}


# ---------------------------------------------------------------------------
# Diffusion model (simulated)
# ---------------------------------------------------------------------------

class DiffusionModel:
    """Simulated text-to-image diffusion model.

    In practice, this uses a UNet with cross-attention to text embeddings.
    """

    def __init__(self, steps: int = 50):
        self.steps = steps

    def generate(self, prompt: str) -> Image:
        """Generate an image from a text prompt.

        Simulated: returns a random image, but in practice involves:
        1. Start with pure noise
        2. For t = steps...1, predict noise and remove it
        3. The UNet is conditioned on text embeddings via cross-attention
        """
        print(f"Generating image for: '{prompt}' ({self.steps} steps)")
        # Simulate progressively denoising
        noise_level = 1.0
        for step in range(self.steps):
            noise_level *= (1 - 1.0 / self.steps)
            # In reality: pred_noise = unet(latent, t, text_embeddings)
            # latent = denoise(latent, pred_noise, t)
        return Image(width=512, height=512)


# ---------------------------------------------------------------------------
# Speech recognition (simulated)
# ---------------------------------------------------------------------------

class SpeechRecognizer:
    """Simulated speech-to-text (like Whisper).

    Real implementation: mel spectrogram → encoder → decoder → text tokens.
    """

    def transcribe(self, audio_data: bytes) -> str:
        """Simulate transcribing audio to text."""
        # In practice, decode mel spectrogram through a transformer
        return "This is a simulated transcription of the audio input."


# ---------------------------------------------------------------------------
# Text-to-Speech (simulated)
# ---------------------------------------------------------------------------

class TextToSpeech:
    """Simulated text-to-speech (like ElevenLabs)."""

    def synthesize(self, text: str) -> bytes:
        """Simulate converting text to speech audio."""
        # In practice, use a vocoder (e.g., HiFi-GAN) on mel spectrograms
        print(f"Synthesizing speech for: '{text[:30]}...'")
        return b"simulated_audio_data"


# ---------------------------------------------------------------------------
# Vision-Language Model (VLM) for image captioning / VQA
# ---------------------------------------------------------------------------

class VisionLanguageModel:
    """Simulated VLM (like GPT-4V / LLaVA).

    Architecture: vision encoder + connector + LLM.
    """

    def __init__(self):
        self.vision_encoder = ImageEncoder()
        self.connector = lambda x: x  # maps image emb → text emb space

    def caption(self, image: Image) -> str:
        """Generate a caption for an image."""
        img_emb = self.vision_encoder.encode(image)
        # In practice: feed image embedding + "<image>Describe this image." to LLM
        captions = [
            "A photo of a landscape with mountains and a lake.",
            "A person holding a smartphone in a cafe.",
            "A cat sitting on a windowsill.",
            "A plate of pasta with tomato sauce.",
        ]
        random.seed(hash(str(img_emb[:10])) % (2**31))
        return random.choice(captions)

    def answer_question(self, image: Image, question: str) -> str:
        """Answer a question about an image."""
        # In practice: embed image + text, feed to LLM
        img_emb = self.vision_encoder.encode(image)
        if "what" in question.lower():
            return "I can see several objects in the image."
        if "how many" in question.lower():
            return "There appear to be 3 items in the image."
        return "Based on the image, I think the answer is yes."


# ---------------------------------------------------------------------------
# Example: Multimodal interactions
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("Module 10: Multimodal Generative AI: Vision & Audio")
    print("=" * 60)

    # 1. Image patches (like Vision Transformer)
    print("\n--- Image Patches (ViT) ---")
    img = Image(width=64, height=64, channels=3)
    patches = img.to_patches(patch_size=16)
    print(f"Image: {img.width}x{img.height}x{img.channels}")
    print(f"Patches: {len(patches)} patches of {len(patches[0])} values")

    # 2. CLIP zero-shot classification
    print("\n--- CLIP Zero-Shot Classification ---")
    clip = CLIPModel()
    classes = ["dog", "cat", "car", "house"]
    scores = clip.zero_shot_classify(img, classes)
    for name, prob in sorted(scores.items(), key=lambda x: -x[1]):
        print(f"  {name}: {prob:.2%}")

    # 3. Image captioning (VLM)
    print("\n--- Image Captioning ---")
    vlm = VisionLanguageModel()
    caption = vlm.caption(img)
    print(f"Caption: {caption}")

    # 4. Visual Question Answering
    print("\n--- Visual QA ---")
    answer = vlm.answer_question(img, "What is in this image?")
    print(f"Q: What is in this image?")
    print(f"A: {answer}")

    # 5. Text-to-Image generation (diffusion)
    print("\n--- Text-to-Image Generation ---")
    diffusion = DiffusionModel(steps=10)
    generated = diffusion.generate("a beautiful sunset over mountains")
    print(f"Generated image: {generated.width}x{generated.height}")

    # 6. Image-to-text similarity
    print("\n--- Image-Text Similarity ---")
    descriptions = ["a photo of a dog", "a landscape photo", "someone eating food"]
    for desc in descriptions:
        sim = clip.similarity(img, desc)
        print(f"  Similarity to '{desc}': {sim:.4f}")

    # 7. Speech pipeline
    print("\n--- Speech Pipeline ---")
    asr = SpeechRecognizer()
    tts = TextToSpeech()

    audio = b"simulated_audio_input"
    text = asr.transcribe(audio)
    print(f"Speech-to-Text: '{text}'")

    response_text = "Here is the answer to your question."
    speech_output = tts.synthesize(response_text)
    print(f"Text-to-Speech: {len(speech_output)} bytes of audio")