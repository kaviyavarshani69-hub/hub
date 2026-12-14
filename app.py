
import streamlit as st
import cv2
import av

from ultralytics import YOLO
from streamlit_webrtc import (
    webrtc_streamer,
    VideoProcessorBase
)

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Person Detection System",
    page_icon="👥",
    layout="wide"
)

st.title("Person Detection and Counting System")

st.write(
    "This system detects and counts persons in live webcam video "
    "using the YOLO26 pretrained model."
)

st.divider()


# --------------------------------
# LOAD YOLO MODEL
# --------------------------------

@st.cache_resource
def load_model():
    return YOLO("yolo26n.pt")


model = load_model()


# --------------------------------
# PERSON DETECTION PROCESSOR
# --------------------------------

class PersonDetector(VideoProcessorBase):

    def __init__(self):
        self.model = model

    def recv(self, frame):

        # Convert WebRTC frame to OpenCV format
        img = frame.to_ndarray(format="bgr24")

        # Correct camera mirror / reverse effect
        img = cv2.flip(img, 1)

        # Resize input frame
        img = cv2.resize(img, (640, 360))

        # Detect only persons
        results = self.model.predict(
            source=img,
            classes=[0],
            conf=0.5,
            imgsz=416,
            device="cpu",
            verbose=False
        )

        # Draw detection boxes
        output = results[0].plot()

        # Count persons in current frame
        person_count = len(results[0].boxes)

        # Display person count
        cv2.putText(
            output,
            f"Persons Detected: {person_count}",
            (15, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        # Live video display size
        output = cv2.resize(output, (600, 338))

        return av.VideoFrame.from_ndarray(
            output,
            format="bgr24"
        )


# --------------------------------
# LIVE CAMERA SECTION
# --------------------------------

st.subheader("Live Person Detection")

st.write("Allow camera access when your browser asks for permission.")

left, center, right = st.columns([1, 2, 1])

with center:

    ctx = webrtc_streamer(
        key="person-counter",
        video_processor_factory=PersonDetector,

        media_stream_constraints={
            "video": True,
            "audio": False
        },

        async_processing=True,

        video_html_attrs={
            "style": {
                "width": "100%",
                "maxWidth": "600px",
                "height": "338px",
                "margin": "auto",
                "objectFit": "contain"
            },
            "autoPlay": True,
            "controls": False,
            "muted": True
        }
    )


# --------------------------------
# PROJECT INFORMATION
# --------------------------------

st.divider()

st.subheader("Project Information")

col1, col2 = st.columns(2)

with col1:
    st.info("Model: YOLO26 Nano")

with col2:
    st.info("Detection Class: Person Only")

st.caption(
    "Note: The count represents persons detected in the current frame, "
    "not unique persons over time."
)



