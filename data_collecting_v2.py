import os
import cv2

capture = cv2.VideoCapture(0)

if capture.isOpened():

    DATA_DIR = './Data'

    if not os.path.exists(DATA_DIR):
        os.mkdir(DATA_DIR)

    labels = ["A","B","C","H","I","_"]
    frame_num = 100


    for label in labels:
        count = 1
        DIR_PATH = os.path.join(DATA_DIR, label)

        if not os.path.exists(DIR_PATH):
            os.mkdir(DIR_PATH)

        while cv2.waitKey(1) != ord("q"):
            ret, frame = capture.read()

            if not ret:
                print("La lecture est interrompu!!")
                exit()
                
            cv2.putText(frame,"if u are ready press q ",(100,100),cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)
            cv2.imshow("frame", frame)


        print("collecting image for ", label, "...")

        
        for i in range(frame_num):
            ret, frame = capture.read()

            if not ret:
                print("La lecture est interrompu!!")
                exit()
            
            cv2.imshow("frame", frame)

            cv2.waitKey(1)

            cv2.imwrite(os.path.join(DIR_PATH,label + str(count) + '.jpg'),frame)
            count += 1
        
        print("la collection de ", label," est bien effectuée!!")

    
capture.release()
cv2.destroyAllWindows()
