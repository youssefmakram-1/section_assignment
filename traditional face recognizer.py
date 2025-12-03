import cv2
import os
import numpy as np


def detect_face(image_path):
    gray_img = cv2.imread(image_path, 0)
    classifier = cv2.CascadeClassifier(r'C:\Users\xpuff\Downloads\haarcascade_frontalface_alt.xml')
    face = classifier.detectMultiScale(gray_img, 1.2, 3)
    if len(face) == 0:
        return 'no face detected'
    x, y, w, h = face[0]
    return gray_img[y:y + w, x:x + h], face[0]


def prepare_data(path):
    faces, labels = [], []
    for folder in os.listdir(path):
        label = int(folder.replace('s', ''))
        for i, image in enumerate(os.listdir(os.path.join(path, folder)), 1):
            image_path = os.path.join(path, folder, image)
            face = detect_face(image_path)
            cv2.imshow(str(i), face[0])
            cv2.waitKey(500)
            cv2.destroyAllWindows()
            faces.append(face[0])
            labels.append(label)
    return faces, labels


def train_model(faces, labels):
    face_recognizer = cv2.face.LBPHFaceRecognizer_create()
    #     faces_resized = [cv2.resize(face, (200,200)) for face in faces] # in case of fisher/eigen face

    face_recognizer.train(faces, np.array(labels))
    return face_recognizer


def predict(model, subjects, image_path):
    image = cv2.imread(image_path)
    face_img, face_box = detect_face(image_path)
    #     face_img = cv2.resize(face_img, (200,200)) # in case of using lda or eigenface
    label = subjects[model.predict_label(face_img)]
    cv2.rectangle(image, (face_box[0], face_box[1]), (face_box[0] + face_box[2], face_box[1] + face_box[3]), (0, 255, 0), 3)
    cv2.putText(image, label, (face_box[0], face_box[1] - 20), cv2.FONT_ITALIC, 1, (0, 255, 0), 2)
    cv2.imshow('prediction window', image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


face_model = train_model(*prepare_data(r'C:\Users\xpuff\Downloads\face\training'))

subjects = ["don't know",'andrew','RDJ','CR7']
(predict(face_model,subjects,r'C:\Users\xpuff\Downloads\face\test\test1.jpg'))
(predict(face_model,subjects,r'C:\Users\xpuff\Downloads\face\test\test2.png'))
(predict(face_model,subjects,r'C:\Users\xpuff\Downloads\face\test\test3.png'))