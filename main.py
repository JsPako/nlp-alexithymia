# Python program made for the Synoptic Project
# Created by Jakub Swiniarski 
# ID: 22544938

# Required imports
import random
import dataset
from logs import Logger

random.seed(22544938)

if __name__ == "__main__":
    log = Logger("Testing")
    dataset.sentiment(log)
    dataset.emotion(log)

    


    