import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
import streamlit as st

data = pd.read_csv("C:/Users/parth/hitu/Documents/MSC cs/sem 4/final year project/spam.csv") #python spamdetection.py
print(data.head(10))

print(data.shape)

data.drop_duplicates(inplace = True)
print(data.shape)

print(data.isnull().sum())

data.drop_duplicates(inplace=True)
data['Category'] = data['Category'].replace(['ham','spam'],['Not Spam','Spam'])
print(data.head())

msg = data['Message']
cat = data['Category']

(msg_train,msg_test,cat_train,cat_test) = train_test_split(msg,cat,test_size=0.2)

cv = CountVectorizer(stop_words='english')
features = cv.fit_transform(msg_train)

#creating model

model = MultinomialNB()
model.fit(features,cat_train)

#test our model
features_test = cv.transform(msg_test)
print(model.score(features_test,cat_test))

#predict the data
message = cv.transform(['Congratulations, you have won the prizess']).toarray()
result = model.predict(message)
print(result)

def predict(message):
    input_message = cv.transform([message]).toarray()
    result = model.predict(input_message)
    return result

output = predict('Congratulations, you won a lottery!!')
print(output)

st.header('Spam Detection')

input_mess = st.text_input('Enter Message here')

if st.button('Validate'):
    output = predict(input_mess)
    st.markdown(output)

