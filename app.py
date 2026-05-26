"""
Multi-Modal University Chatbot System
Assignment 5
"""

# ---------------------------------------------------
# IMPORTS
# ---------------------------------------------------

import speech_recognition as sr
import pyttsx3
import time
import msvcrt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# ---------------------------------------------------
# TEXT TO SPEECH MODULE
# ---------------------------------------------------

def speak_text(text):
    """
    Convert chatbot response into speech.
    """

    try:

        engine = pyttsx3.init()

        engine.setProperty('rate', 165)

        voices = engine.getProperty('voices')

        # Female voice (On windows index 1)
        if len(voices) > 1:
            engine.setProperty('voice', voices[1].id)

        engine.say(text)

        engine.runAndWait()

        time.sleep(0.3)

        engine.stop()

    except Exception as e:

        print("TTS Error:", e)

# ---------------------------------------------------
# SPAM DETECTION MODULE
# ---------------------------------------------------

spam_keywords = [

    "buy now",
    "free money",
    "promotion",
    "bitcoin",
    "cheap iphone",
    "earn money",
    "click here",
    "lottery",
    "free netflix",
    "win cash",
    "crypto investment"
]

def is_spam(query):
    """
    Detect whether user query is spam.
    """

    query = query.lower()

    for keyword in spam_keywords:

        if keyword in query:
            return True

    return False

# ---------------------------------------------------
# INTENT IDENTIFICATION MODULE
# ---------------------------------------------------

training_sentences = [

    # Admission
    "How can I apply for admission",
    "What is admission process",
    "Are admissions open",
    "Admission deadline",
    "Can I apply for BSSE",
    "BSSE admissions open",
    "How to get admission",
    "Requirements for admission",
    "Admission criteria",
    "Admission form",
    "University admissions",
    "Apply for software engineering",

    # Fee
    "Tell me fee structure",
    "What are semester charges",
    "How much is semester fee",
    "Fee for BSSE",
    "What is tuition fee",
    "Hostel charges",
    "SE fee structure",
    "Payment method",
    "Fee voucher",
    "Semester cost",
    "How much fee",

    # Courses
    "Available courses",
    "What subjects are offered",
    "Programs offered",
    "Which degrees are available",
    "Course list",
    "What programs do you have",
    "Subjects in BSSE",
    "Software engineering courses",
    "AI courses",
    "Cyber security subjects",

    # Schedule
    "Class schedule",
    "Exam timetable",
    "When are classes",
    "Show class timings",
    "Date sheet",
    "Lecture schedule",
    "Exam schedule",
    "Timetable for exams",
    "Semester calendar",
    "Weekly timetable"
]

training_labels = [

    # Admission
    "admission",
    "admission",
    "admission",
    "admission",
    "admission",
    "admission",
    "admission",
    "admission",
    "admission",
    "admission",
    "admission",
    "admission",

    # Fee
    "fee",
    "fee",
    "fee",
    "fee",
    "fee",
    "fee",
    "fee",
    "fee",
    "fee",
    "fee",
    "fee",

    # Courses
    "courses",
    "courses",
    "courses",
    "courses",
    "courses",
    "courses",
    "courses",
    "courses",
    "courses",
    "courses",

    # Schedule
    "schedule",
    "schedule",
    "schedule",
    "schedule",
    "schedule",
    "schedule",
    "schedule",
    "schedule",
    "schedule",
    "schedule"
]

# ---------------------------------------------------
# TF-IDF VECTORIZATION
# ---------------------------------------------------

vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words='english'
)

X = vectorizer.fit_transform(training_sentences)

# ---------------------------------------------------
# MACHINE LEARNING MODEL
# ---------------------------------------------------

model = MultinomialNB()

model.fit(X, training_labels)

# ---------------------------------------------------
# INTENT DETECTION FUNCTION
# ---------------------------------------------------

def detect_intent(query):
    """
    Detect user intent using ML classification.
    """

    transformed_query = vectorizer.transform([query.lower()])

    prediction = model.predict(transformed_query)[0]

    probabilities = model.predict_proba(transformed_query)[0]

    confidence = max(probabilities)

    # Confidence threshold handling

    if confidence < 0.45:
        return "unknown", confidence

    return prediction, confidence

# ---------------------------------------------------
# RESPONSE GENERATION MODULE
# ---------------------------------------------------

def generate_response(intent, query):
    """
    Generate chatbot response.
    """

    query = query.lower()

    # ---------------------------------------------------

    if intent == "admission":

        if "bsse" in query:
            return "BSSE admissions are currently open."

        elif "software engineering" in query:
            return "Software Engineering admissions are open."

        return "Admissions are open. Visit the university admission office."

    elif intent == "fee":

        if "cs" in query:
            return "The CS semester fee is approximately 220,000 PKR."

        elif "se" in query:
            return "BSSE semester fee is approximately 225,000 PKR."

        return "The semester fee varies by department."

    elif intent == "courses":

        return "We offer courses in CS, SE, AI, Data Science, and Cyber Security."

    elif intent == "schedule":

        return "Class schedules are uploaded on the student portal."

    elif intent == "unknown":

        return "Sorry, I could not understand your request."

    else:

        return "Sorry, I could not understand your request."

# ---------------------------------------------------
# SPEECH TO TEXT MODULE
# ---------------------------------------------------

recognizer = sr.Recognizer()

def voice_input():
    """
    Capture voice input and convert to text.
    """

    with sr.Microphone() as source:

        print("\nListening...")

        recognizer.adjust_for_ambient_noise(source, duration=1)

        audio = recognizer.listen(source)

        try:

            text = recognizer.recognize_google(audio)

            print("Recognized Text:", text)

            return text

        except sr.UnknownValueError:

            print("Could not understand audio.")

            return ""

        except sr.RequestError:

            print("Speech service unavailable.")

            return ""

# ---------------------------------------------------
# EXIT HANDLING
# ---------------------------------------------------

def should_exit(query):
    """
    Check whether user wants to exit chatbot.
    """

    if not query:
        return False

    query = query.strip().lower()

    exit_commands = [
        "esc"
    ]

    return query in exit_commands

# ---------------------------------------------------
# MAIN CHATBOT PROCESSING PIPELINE
# ---------------------------------------------------

def process_query(query):
    """
    Main chatbot processing flow.
    """

    # ---------------------------------------------------
    # Spam Detection
    # ---------------------------------------------------
    
    if not query.strip():

        print("No valid input detected.")
        return
    if is_spam(query):

        response = "This query is classified as spam."

        print("\nBot:", response)

        speak_text(response)

        return

    # ---------------------------------------------------
    # Intent Detection
    # ---------------------------------------------------

    intent, confidence = detect_intent(query)

    print(f"\nDetected Intent: {intent}")

    print(f"Confidence Score: {confidence:.2f}")

    # ---------------------------------------------------
    # Response Generation
    # ---------------------------------------------------

    response = generate_response(intent, query)

    print("Bot:", response)

    speak_text(response)

# ---------------------------------------------------
# TEXT MODE
# ---------------------------------------------------

def text_mode():
    """
    Handle text interaction mode.
    """

    print("\n===== TEXT MODE =====")
    print("Press ESC key to return to main menu.")

    while True:

        # Detect physical ESC key
        if esc_pressed():

            print("\nExiting Text Mode...")

            break

        query = input("\nYou: ")

        if should_exit(query):

            print("Exiting Text Mode...")

            break

        process_query(query)

# ---------------------------------------------------
# VOICE MODE
# ---------------------------------------------------

def voice_mode():
    """
    Handle voice interaction mode.
    """

    print("\n===== VOICE MODE =====")
    print("Press ESC key to return to main menu.")

    while True:

        # Detect physical ESC key
        if esc_pressed():

            print("\nExiting Voice Mode...")

            speak_text("Exiting voice mode")

            break

        query = voice_input()

        if should_exit(query):

            print("Exiting Voice Mode...")

            speak_text("Exiting voice mode")

            break

        process_query(query)
# ---------------------------------------------------
# HYBRID MODE
# ---------------------------------------------------

def hybrid_mode():
    """
    Allow switching between text and voice dynamically.
    """

    while True:

        # Detect physical ESC key
        if esc_pressed():

            print("\nExiting Hybrid Mode...")

            break

        print("\n===== HYBRID MODE =====")
        print("1. Text Input")
        print("2. Voice Input")
        print("3. Exit Hybrid Mode")

        choice = input("Select option: ").strip()

        # ---------------------------------------------------

        if choice == "1":

            query = input("\nYou: ")

            if should_exit(query):

                print("Returning to Hybrid Menu...")

                continue

            process_query(query)

        # ---------------------------------------------------

        elif choice == "2":

            query = voice_input()

            if should_exit(query):

                print("Returning to Hybrid Menu...")

                continue

            process_query(query)

        # ---------------------------------------------------

        elif choice == "3":

            print("Exiting Hybrid Mode...")

            break

        # ---------------------------------------------------

        else:

            print("Invalid choice.")
            
def esc_pressed():
    """
    Detect physical ESC key press.
    """

    if msvcrt.kbhit():

        key = msvcrt.getch()

        if key == b'\x1b':
            return True

    return False

# ---------------------------------------------------
# MAIN MENU SYSTEM
# ---------------------------------------------------

def main():
    """
    Main chatbot menu system.
    """

    while True:

        print("\n===================================")
        print("   UNIVERSITY CHATBOT SYSTEM")
        print("===================================")

        print("1. Text Mode")
        print("2. Voice Mode")
        print("3. Hybrid Mode")
        print("4. Exit")

        choice = input("\nEnter choice: ").strip()

        # ---------------------------------------------------

        if choice == "1":

            text_mode()

        # ---------------------------------------------------

        elif choice == "2":

            voice_mode()

        # ---------------------------------------------------

        elif choice == "3":

            hybrid_mode()

        # ---------------------------------------------------

        elif choice == "4":

            print("\nExiting chatbot...")

            speak_text("Goodbye")

            break

        # ---------------------------------------------------

        else:

            print("Invalid choice.")

# ---------------------------------------------------
# PROGRAM ENTRY POINT
# ---------------------------------------------------

if __name__ == "__main__":

    main()