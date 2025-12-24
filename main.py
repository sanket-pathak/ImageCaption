# will train the model 

import string
from PIL import Image
import numpy as np
import os
from pickle import dump, load  #takes time, load later on
import tensorflow as tf
print("Tensorflow version:", tf.__version__)
import matplotlib.pyplot as plt
from tensorflow.keras.applications.xception import Xception, preprocess_input
#transfer learning, in fine tuning
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical, get_file
from tensorflow.keras.layers import add
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import Input, Dense, LSTM, Embedding, Dropout

from tqdm import tqdm
tqdm().pandas()

#image --> Exception Model -->Features of the Image

#loads all the images
def load_doc(filename):
    file = open(filename, 'r')
    text = file.read()
    file.close()
    return text 

def all_img_caption(filename):
    file = load_doc(filename)
    captions = file.split('\n') #each has five captions
    descriptions = {}
    for caption in captions[:-1]:
        img, caption = caption.split(',', 1)
        if img[:-2] not in descriptions:  #removing #0, #1, #2, #3, #4
            descriptions[img[:-2]] = [caption]
        else:
            descriptions[img[:-2]].append(caption)
    return descriptions

#data cleaning
#upper case lower case, no numbers only ascii letters

def cleaning_text(captions):
    table = str.maketrans('', '', string.punctuation) #remove all punctuations
    for img, caps in captions.items():
        for i, img_caption in enumerate(caps):
            img_caption.replace("-", "")
            desc = img_caption.split()
            desc = [word.lower() for word in desc]
            desc = [word.translate(table) for word in desc]
            desc = [word for word in desc if (len(word))>1]

            #remove all numbers
            desc = [word for word in desc if (word.isalpha())]

            img_caption = ' '.join(desc)
            captions[img][i] = img_caption
    return captions

#upgrading the vocabulary, unique words, each word a particular number in the tokenisation
def text_vocabulary(descriptions):
    vocab = set()
    for key in descriptions.keys():
        [vocab.update(d.split()) for d in descriptions[key]]
    return vocab

def save_descriptions(descriptions, filename):
    lines = list()
    for key, desc_list in descriptions.items():
        for desc in desc_list:
            lines.append(key + '\t' + desc)
    data = "\n".join(lines)
    file = open(filename, 'w')
    file.write(data)
    file.close()


#train the model, prepare our dataset
dataset_text = "Flickr8k_text"
dataset_images = "Flickr8k_Dataset"

filename = os.path.join(dataset_text, "Flickr8k_text.txt")
descriptions = all_img_caption(filename)
print("length of description = ", len(descriptions))


clean_descriptions = cleaning_text(descriptions)
vocabulary = text_vocabulary(clean_descriptions)
print("length of vocabulary = ", len(vocabulary))

save_descriptions(clean_descriptions, "Flickr8k_text/Flickr8k_cleaned.txt")

#run it right now

def download_with_retry(url, filename, max_retries=3):
    for attempt in range(max_retries):
        try:
            return get_file(filename, url)
        except Exception as e:
            if attempt == max_retries - 1:
                raise e
            print(f"Download attempt failed")
            time.sleep(3)

weights_url = "https://storage.googleapis.com/tensorflow/keras-applications/xception/xception_weights_tf_dim_ordering_tf_kernels_notop.h5"
weights_path = download_with_retry(weights_url, 'xception_weights.h5')
model = Xception(include_top=False, pooling="avg", weights=weights_path)
#this model is excellent at extracting the feature, we dont't want the last layer, we don't want to classify the image

#let's extract the feature from each image and then store them
def extract_features(directory):
    features = {}
    valid_images = ['.jpg', '.jpeg', '.png']
    for img in tqdm(os.listdir(directory)):
        ext = os.path.splitext(img)[1].lower()
        if ext not in valid_images:
            continue
        filename = directory + "/" + img
        image = Image.open(filename)
        image = image.resize((299, 299)) #Xception model accepts image of that size
        image = np.expand_dims(image, axis = 0) #basically adds one extra dimension to the image
        image = image/127.5
        #neural networks accept images in batches
        image = image - 1.0
        feature = model.predict(image)
        #these features will be transferred to new model. LSTM there, then we get the caption out
        features[img] = feature
    return features

features = extract_features(dataset_images)
dump(features, open("features.p", "wb"))

#run it now
features = load(open("features.p", "rb"))
def load_photos(filename):
    file = load_doc(filename)
    photos = file.split("\n")[:-1]
    photos_present = [photo for photo in photos if os.path.exists(os.path.join(dataset_images, photo))]
    #has to be present in the directory
    return photos_present

def load_clean_descriptions(filename, photos):
    file = load_doc(filename)
    descriptions = {}
    for line in file.split("\n"):
        words = line.split()
        if len(words)<1:
            continue
        image, image_caption = words[0], words[1:]
        if image in photos:
            if image not in descriptions:
                descriptions[image] = []
            desc = '<start>' + " ".join(image_caption) + ' <end>'
            descriptions[image].append(desc)
    return descriptions

def load_features(photos):
    all_features = load(open("features.p", "rb"))
    features = {k:all_features[k] for k in photos} #dictionary
    print(features)
    return features

filename = dataset_text + "/" + "Flickr_8k.trainImages.txt"
train_imgs = list(features.keys())   #temporarily changed
train_descriptions = load_clean_descriptions(
    "Flickr8k_text/Flickr8k_cleaned.txt",               #changed here
    train_imgs
)
train_features = load_features(train_imgs)

def dict_to_list(descriptions):
    all_desc = []
    for key in descriptions.keys():
        [all_desc.append(d) for d in descriptions[key]]
    return all_desc

#creating the tokeniser
def create_tokenizer(descriptions):
    desc_list = dict_to_list(descriptions)
    tokenizer = Tokenizer()
    tokenizer.fit_on_texts(desc_list)
    return tokenizer

tokenizer = create_tokenizer(train_descriptions)

dump(tokenizer, open("tokenizer.p", "wb"))

vocab_size = len(tokenizer.word_index) + 1
print(vocab_size)

#pad each of the descriptions so each of them are of the same length
def max_length(descriptions):
    desc_list = dict_to_list(descriptions)
    return max(len(d.split()) for d in desc_list)

#we're predicting word by word!
max_length = max_length(train_descriptions)
print(max_length)

#tensorflow, use the data generator
def data_generator(descriptions, features, tokenizer, max_length):
    def generator():
        while True:
            for key, description_list in descriptions.items():
                feature = features[key][0]
                #this is the way gpt3 does
                input_image, input_sequence, output_word = create_sequences(tokenizer, max_length, descriptions, feature)
                for i in range(len(input_image)):
                    yield {'input_1': input_image[i], 'input_2': input_sequence[i]}, output_word[i]
        output_signature = (
            {
                'input_1' : tf.TensorSpec(shape=(2048,), dtype = (tf.float32)),
                'input_2' : tf.TensorSpec(shape=(max_length,), dtype = (tf.int32)),
        },
        tf.TensorSpec(shape=(vocab_size,), dtype=tf.float32)
        )
    
        dataset = tf.data.Dataset.from_generator(
            generator, 
            output_signature=output_signature
        )

        return dataset.batch(32)
    
def create_sequences(token, max_length, desc_list, feature):
    X1, X2, y = list(), list(), list()
    for desc in desc_list:
        seq = tokenizer.texts_to_sequences([desc])[0]
        for i in range(1, len(seq)):
            in_seq, out_seq = seq[:i], seq[i] 
            #"a"     "cat"
            #and     "a human"
            in_seq = pad_sequences([in_seq], maxlen=max_length)[0]
            out_seq = to_categorical([out_seq], num_classes=vocab_size)[0]
            X1.append(feature) #same feature for a particular image
            X2.append(in_seq)
            y.append(out_seq)

    return np.array(X1), np.array(X2), np.array(y)
dataset = data_generator(train_descriptions, features, tokenizer, max_length)
for (a, b) in dataset.take(1):
    print(a['input_1'].shape, a['input_2'].shape, b.shape)
    break

def define_model(vocab_size, max_length):
    #CNN model from 2048 nodes to 256 nodes
    inputs1 = Input(shape=(2048,), name='input_1')
    fe1 = Dropout(0.5)(inputs1) #we don't want any overfitting
    #taking the features, dropping them out and making a fully connected layer at the end. For each datapoint
    # we're doing this. CNN
    fe2 = Dense(256, activation='relu')(fe1)

    #LSTM Sequence Model
    inputs2 = Input(shape=(max_length,), name='input_2')
    se1 = Embedding(vocab_size,256,mask_zero=True)(inputs2)
    se2 = Dropout(0.5)(se1)
    se3 = LSTM(256)(se2) #processes the seq to two axis vector 
    #watch 3blue 1 brown video on embeddings....

    decoder1 = add([fe2, se3])
    decoder2 = Dense(256, activation='relu')(decoder1)
    outputs = Dense(vocab_size, activation='softmax')(decoder2)
    model = Model(inputs=[inputs1, inputs2], outputs=outputs)

    model.compile(loss='categorical_crossentropy', optimizer = 'adam')
    print(model.summary())
    return model

#everything is done, model training is left
model = define_model(vocab_size, max_length)

epochs = 10

steps_per_epoch = 5

os.mkdir('models')
for i in range(epochs):
    dataset = data_generator(train_descriptions, train_features, tokenizer, max_length)
    model.fit(dataset, epochs, steps_per_epoch, verbose=1)
    model.save("models/model_"+str(i)+".h5")


