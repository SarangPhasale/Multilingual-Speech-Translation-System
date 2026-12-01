import os
import re
import uuid
import tempfile
from pathlib import Path
from collections import Counter

from flask import Flask, render_template, request, jsonify, url_for
from werkzeug.utils import secure_filename

from faster_whisper import WhisperModel
import translators as ts
from gtts import gTTS

from indic_transliteration.sanscript import (
    transliterate,
    DEVANAGARI,
    ITRANS
)

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024

AUDIO_DIR = Path(app.static_folder) / "audio"
AUDIO_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {
    ".wav",
    ".mp3",
    ".m4a",
    ".webm",
    ".ogg",
    ".flac",
    ".mp4"
}

LANGUAGES = {
    "en": "English",
    "hi": "Hindi",
    "mr": "Marathi",
    "gu": "Gujarati",
    "ta": "Tamil",
    "te": "Telugu",
    "kn": "Kannada",
    "bn": "Bengali",
    "ur": "Urdu",
    "fr": "French",
    "es": "Spanish",
}


model = WhisperModel(
    "tiny",
    device="cpu",
    compute_type="int8",
    cpu_threads=1,
    num_workers=1
)

def clean_text(text):
    """Clean unnecessary spaces and line breaks."""

    if not text:
        return ""

    text = text.strip()
    text = re.sub(r"\s+", " ", text)

    return text
def apply_sentence_case(text):
    """
    Convert romanized text into sentence case.

    Example:
    namaste aap kaise hain. mera naam sarang hai.

    Output:
    Namaste aap kaise hain. Mera naam sarang hai.
    """

    if not text:
        return ""

    text = clean_text(text).lower()

    # Add a space after sentence-ending punctuation
    text = re.sub(r"([.!?।])(?=\S)", r"\1 ", text)

    result = []
    capitalize_next = True

    for char in text:

        if char.isalpha():

            if capitalize_next:
                result.append(char.upper())
                capitalize_next = False
            else:
                result.append(char)

        else:
            result.append(char)

            if char in ".!?।":
                capitalize_next = True

    return "".join(result)

def romanize(text, language):
    """
    Convert Hindi or Marathi Devanagari text
    into Roman transliteration.
    """

    if language not in {"hi", "mr"}:
        return ""

    if not text:
        return ""

    try:

        romanized_text = transliterate(
            text,
            DEVANAGARI,
            ITRANS
        )

        romanized_text = clean_text(romanized_text)

        # Apply sentence case
        romanized_text = apply_sentence_case(
            romanized_text
        )

        return romanized_text

    except Exception as e:

        app.logger.exception(
            "Romanization failed: %s",
            e
        )

        return ""


def make_summary(text, max_sentences=3):
    """
    Generate an extractive summary using word frequency.

    The function selects important sentences
    from the original text.
    """

    text = clean_text(text)

    if not text:
        return ""

    # Split text into sentences
    sentences = re.split(
        r"(?<=[.!?।])\s+",
        text
    )

    # Remove empty and duplicate sentences
    sentences = list(dict.fromkeys(
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ))

    if len(sentences) <= max_sentences:
        return " ".join(sentences)

    # Extract words
    words = re.findall(
        r"\w+",
        text.lower()
    )

    stop_words = {
        "the", "is", "a", "an", "and",
        "or", "of", "to", "in", "on",
        "for", "it", "this", "that",
        "was", "are", "with", "as",
        "by", "from", "be", "has",
        "have", "had"
    }

    # Count word frequency
    word_counts = Counter(
        word
        for word in words
        if word not in stop_words
    )

    scored_sentences = []

    for index, sentence in enumerate(sentences):

        sentence_words = re.findall(
            r"\w+",
            sentence.lower()
        )

        score = sum(
            word_counts[word]
            for word in sentence_words
        ) / max(len(sentence_words), 1)

        scored_sentences.append(
            (score, index, sentence)
        )

    # Select top-ranked sentences
    selected = sorted(
        scored_sentences,
        key=lambda item: item[0],
        reverse=True
    )[:max_sentences]

    # Restore original sentence order
    selected.sort(
        key=lambda item: item[1]
    )

    summary = " ".join(
        item[2]
        for item in selected
    )

    return summary

@app.route("/")
def index():

    return render_template(
        "index.html",
        languages=LANGUAGES
    )
@app.route("/transcribe", methods=["POST"])
def transcribe():

    temp_path = None

    try:

        # Check whether audio file exists
        if "audio" not in request.files:

            return jsonify({
                "error": "No audio file provided."
            }), 400

        audio = request.files["audio"]

        if not audio.filename:

            return jsonify({
                "error": "Please select an audio file."
            }), 400

        # Secure the uploaded filename
        filename = secure_filename(
            audio.filename
        )

        extension = Path(filename).suffix.lower()

        # Validate audio format
        if extension not in ALLOWED_EXTENSIONS:

            return jsonify({
                "error": "Unsupported audio format."
            }), 400

        # Save uploaded audio temporarily
        with tempfile.NamedTemporaryFile(
            suffix=extension,
            delete=False
        ) as temp:

            audio.save(temp.name)
            temp_path = temp.name

        # Faster Whisper transcription
        segments, info = model.transcribe(
            temp_path,
            beam_size=5,
            best_of=5,
            temperature=0,
            patience=1.0,
            vad_filter=True,
            condition_on_previous_text=False
        )

        # Convert generator into list
        segments = list(segments)

        # Join transcript segments with proper spacing
        transcript = " ".join(
            segment.text.strip()
            for segment in segments
            if segment.text.strip()
        )

        transcript = clean_text(transcript)

        if not transcript:

            return jsonify({
                "error": "No speech could be recognised. Please try a clearer recording."
            }), 422

        return jsonify({

            "transcript": transcript,

            "detected_language": info.language,

            "language_probability": round(
                info.language_probability,
                3
            )

        })

    except Exception as e:

        app.logger.exception(
            "Transcription failed"
        )

        return jsonify({
            "error": f"Transcription failed: {str(e)}"
        }), 500

    finally:

        # Delete temporary audio file
        if temp_path and os.path.exists(temp_path):

            os.remove(temp_path)

def translate_text(text, target):

    """
    Translate text using Google translator.
    If Google fails, try Bing.
    """

    translation_services = [
        "google",
        "bing"
    ]

    for service in translation_services:

        try:

            translated = ts.translate_text(
                query_text=text,
                from_language="auto",
                to_language=target,
                translator=service
            )

            if translated and translated.strip():

                return translated.strip()

        except Exception as e:

            app.logger.warning(
                "%s translation failed: %s",
                service,
                e
            )

    raise ValueError(
        "Translation failed. Please try again."
    )

@app.route("/process", methods=["POST"])
def process():

    data = request.get_json(silent=True) or {}

    text = clean_text(
        str(data.get("text", ""))
    )

    target = str(
        data.get("target", "en")
    ).strip()

    # Validate input text
    if not text:

        return jsonify({
            "error": "Enter text or transcribe audio first."
        }), 400

    # Validate target language
    if target not in LANGUAGES:

        return jsonify({
            "error": "Please select a supported language."
        }), 400

    # Validate text length
    if len(text) > 30000:

        return jsonify({
            "error": "Please use text shorter than 30,000 characters."
        }), 400

    audio_path = None

    try:
        translated = translate_text(
            text,
            target
        )
        summary = make_summary(
            text,
            max_sentences=3
        )
        translated_summary = make_summary(
            translated,
            max_sentences=3
        )

        romanized = romanize(
            translated,
            target
        )

        audio_name = (
            f"{uuid.uuid4().hex}.mp3"
        )

        audio_path = AUDIO_DIR / audio_name

        gTTS(
            text=translated,
            lang=target,
            slow=False
        ).save(str(audio_path))

        return jsonify({

            "translated": translated,

            "summary": summary,

            "translated_summary": translated_summary,

            "transliteration": romanized,

            "audio_url": url_for(
                "static",
                filename=f"audio/{audio_name}"
            )

        })

    except Exception as exc:

        app.logger.exception(
            "Processing failed"
        )

        # Remove partially generated audio if needed
        if audio_path and audio_path.exists():

            audio_path.unlink()

        return jsonify({

            "error": (
                f"Translation or speech generation failed: {str(exc)}"
            )

        }), 502

@app.errorhandler(413)
def too_large(_error):

    return jsonify({

        "error": "Audio file is too large. Maximum size is 25 MB."

    }), 413


if __name__ == "__main__":
    app.run(
        debug=False,
        use_reloader=False
    )