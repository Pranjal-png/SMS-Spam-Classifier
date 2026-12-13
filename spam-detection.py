import numpy as np
import pandas as pd

# --- Notebook Code Cell ---
df = pd.read_csv('spam.csv', encoding='latin-1')

# --- Notebook Code Cell ---
df.sample(5)

# --- Notebook Code Cell ---
df.shape

# --- Notebook Code Cell ---
#1. Data Cleaning
#2. EDA
#3. Text Preprocessing
#4. Model Building
#5. Evaluation
#6. Improvement
#7. Website
#8. Deployment

# --- Notebook Code Cell ---
df.info()

# --- Notebook Code Cell ---
#drop last 3 cols
df.drop(columns=['Unnamed: 2', 'Unnamed: 3', 'Unnamed: 4'], inplace=True)

# --- Notebook Code Cell ---
df.sample(5)

# --- Notebook Code Cell ---
#renaming the cols
df.rename(columns={'v1':'target','v2':'text'},inplace=True)
df.sample(5)

# --- Notebook Code Cell ---
from sklearn.preprocessing import LabelEncoder
encoder = LabelEncoder()

# --- Notebook Code Cell ---
df['target']=encoder.fit_transform(df['target'])

# --- Notebook Code Cell ---
df.head()

# --- Notebook Code Cell ---
# missing values
df.isnull().sum()

# --- Notebook Code Cell ---
#check for duplicate values
df.duplicated().sum()

# --- Notebook Code Cell ---
#remove duplicates
df = df.drop_duplicates(keep='first')

# --- Notebook Code Cell ---
df.duplicated().sum()

# --- Notebook Code Cell ---
df.shape

# --- Notebook Code Cell ---
df.head()

# --- Notebook Code Cell ---
df['target'].value_counts()

# --- Notebook Code Cell ---
import matplotlib.pyplot as plt
plt.pie(df['target'].value_counts(),labels=['ham','spam'],autopct="%0.2f")

# --- Notebook Code Cell ---
#Data is imbalanced

# --- Notebook Code Cell ---
import nltk


# --- Notebook Code Cell ---
nltk.download('punkt',download_dir = r"D:\nltk_data")

# --- Notebook Code Cell ---
df['num_characters']=df['text'].apply(len)

# --- Notebook Code Cell ---
df.head()

# --- Notebook Code Cell ---
import nltk

# Make sure nltk looks in D:
nltk.data.path.append(r"D:\nltk_data")

# Download required resources into D
nltk.download('punkt', download_dir=r"D:\nltk_data")
nltk.download('punkt_tab', download_dir=r"D:\nltk_data")


# --- Notebook Code Cell ---
from nltk.tokenize import word_tokenize

df['num_words'] = df['text'].apply(lambda x: len(word_tokenize(str(x))))


# --- Notebook Code Cell ---
df.head()

# --- Notebook Code Cell ---
df['num_sentences']= df['text'].apply(lambda x:len(nltk.sent_tokenize(x)))

# --- Notebook Code Cell ---
df.head()

# --- Notebook Code Cell ---
df[['num_characters','num_words','num_sentences']].describe()

# --- Notebook Code Cell ---
#ham messages
df[df['target']==0][['num_characters','num_words','num_sentences']].describe()

# --- Notebook Code Cell ---
#spam messages
df[df['target']==1][['num_characters','num_words','num_sentences']].describe()

# --- Notebook Code Cell ---
import seaborn as sns

# --- Notebook Code Cell ---
sns.histplot(df[df['target']==0]['num_characters'])
sns.histplot(df[df['target']==1]['num_characters'],color='red')

# --- Notebook Code Cell ---
sns.histplot(df[df['target']==0]['num_words'])
sns.histplot(df[df['target']==1]['num_words'],color='red')

# --- Notebook Code Cell ---
sns.pairplot(df,hue='target')

# --- Notebook Code Cell ---
sns.heatmap(df.corr(numeric_only=True),annot =True)


# --- Notebook Code Cell ---
import nltk
import string
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
ps = PorterStemmer()
def transform_text(text):
    text = text.lower()
    text = nltk.word_tokenize(text)
    
    y=[]
    for i in text:
        if i.isalnum():
            y.append(i)
            
    text = y[:]
    y.clear()
    
    for i in text:
        if i not in stopwords.words('english') and i not in string.punctuation:
            y.append(i)  
            
    text = y[:]
    y.clear()
    
    for i in text:
        y.append(ps.stem(i))
                 
        
        
    return" ".join(y) 

# --- Notebook Code Cell ---

transform_text('I love YOUTUBE lectures on Machine Learning . How about %% you?')

# --- Notebook Code Cell ---
df['transformed_text']=df['text'].apply(transform_text)

# --- Notebook Code Cell ---
df.head()

# --- Notebook Code Cell ---
from wordcloud import WordCloud
wc = WordCloud(width=500,height=500,min_font_size=10,background_color='white')


# --- Notebook Code Cell ---
spam_wc = wc.generate(df[df['target']==1]['transformed_text'].str.cat(sep=" "))

# --- Notebook Code Cell ---
plt.figure(figsize=(15,6))
plt.imshow(spam_wc)

# --- Notebook Code Cell ---
ham_wc = wc.generate(df[df['target']== 0]['transformed_text'].str.cat(sep=" "))

# --- Notebook Code Cell ---
plt.figure(figsize=(15,6))
plt.imshow(ham_wc)

# --- Notebook Code Cell ---
spam_corpus = []
for msg in df[df['target']==1]['transformed_text'].tolist():
    for word in msg.split():
        spam_corpus.append(word)
    

# --- Notebook Code Cell ---
len(spam_corpus)

# --- Notebook Code Cell ---
from collections import Counter
sns.barplot(
    x=pd.DataFrame(Counter(" ".join(df[df['target']==1]['transformed_text']).split()).most_common(30), columns=['word','count'])['word'],
    y=pd.DataFrame(Counter(" ".join(df[df['target']==1]['transformed_text']).split()).most_common(30), columns=['word','count'])['count']
)
plt.xticks(rotation='vertical')
plt.show()


# --- Notebook Code Cell ---
ham_corpus = []
for msg in df[df['target']==0]['transformed_text'].tolist():
    for word in msg.split():
        ham_corpus.append(word)

# --- Notebook Code Cell ---
len(ham_corpus)

# --- Notebook Code Cell ---
from collections import Counter
sns.barplot(
    x=pd.DataFrame(Counter(" ".join(df[df['target']==0]['transformed_text']).split()).most_common(30), columns=['word','count'])['word'],
    y=pd.DataFrame(Counter(" ".join(df[df['target']==0]['transformed_text']).split()).most_common(30), columns=['word','count'])['count']
)
plt.xticks(rotation='vertical')
plt.show()


# --- Notebook Code Cell ---
from sklearn.feature_extraction.text import CountVectorizer , TfidfVectorizer
cv = CountVectorizer()
tfidf = TfidfVectorizer(max_features=3000)

# --- Notebook Code Cell ---
X = tfidf.fit_transform(df['transformed_text']).toarray()

# --- Notebook Code Cell ---
X.shape

# --- Notebook Code Cell ---
y = df['target'].values

# --- Notebook Code Cell ---
y

# --- Notebook Code Cell ---
from sklearn.model_selection import train_test_split

# --- Notebook Code Cell ---
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size = 0.2,random_state=2)

# --- Notebook Code Cell ---
from sklearn.naive_bayes import GaussianNB , MultinomialNB, BernoulliNB
from sklearn.metrics import accuracy_score,confusion_matrix,precision_score

# --- Notebook Code Cell ---
gnb = GaussianNB()
mnb = MultinomialNB()
bnb = BernoulliNB()

# --- Notebook Code Cell ---
gnb.fit(X_train,y_train)
y_pred1 = gnb.predict(X_test)
print(accuracy_score(y_test,y_pred1))
print(confusion_matrix(y_test,y_pred1))
print(precision_score(y_test,y_pred1))

# --- Notebook Code Cell ---
mnb.fit(X_train,y_train)
y_pred2 = mnb.predict(X_test)
print(accuracy_score(y_test,y_pred2))
print(confusion_matrix(y_test,y_pred2))
print(precision_score(y_test,y_pred2))

# --- Notebook Code Cell ---
bnb.fit(X_train,y_train)
y_pred3 = bnb.predict(X_test)
print(accuracy_score(y_test,y_pred3))
print(confusion_matrix(y_test,y_pred3))
print(precision_score(y_test,y_pred3))

# --- Notebook Code Cell ---
#tfidf --> MNB

# --- Notebook Code Cell ---
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.ensemble import BaggingClassifier
from sklearn.ensemble import ExtraTreesClassifier

from sklearn.ensemble import GradientBoostingClassifier
from xgboost import XGBClassifier

# --- Notebook Code Cell ---
svc = SVC(kernel='sigmoid', gamma=1.0)
knc = KNeighborsClassifier()
mnb = MultinomialNB()
dtc = DecisionTreeClassifier(max_depth=5)
lrc = LogisticRegression(solver='liblinear', penalty='l1')
rfc = RandomForestClassifier(n_estimators=50, random_state=2)
abc = AdaBoostClassifier(n_estimators=50, random_state=2)
bc = BaggingClassifier(n_estimators=50, random_state=2)
etc = ExtraTreesClassifier(n_estimators=50, random_state=2)
gbdt = GradientBoostingClassifier(n_estimators=50,random_state=2)
xgb = XGBClassifier(n_estimators=50,random_state=2)

# --- Notebook Code Cell ---
clfs = {
    'SVC' : svc,
    'KN' : knc, 
    'NB': mnb, 
    'DT': dtc, 
    'LR': lrc, 
    'RF': rfc, 
    'AdaBoost': abc, 
    'BgC': bc, 
    'ETC': etc,
    'GBDT':gbdt,
    'xgb':xgb
}

# --- Notebook Code Cell ---
def train_classifier(clf,X_train,y_train,X_test,y_test):
    clf.fit(X_train,y_train)
    y_pred = clf.predict(X_test)
    accuracy = accuracy_score(y_test,y_pred)
    precision = precision_score(y_test,y_pred)
    
    return accuracy,precision


# --- Notebook Code Cell ---
train_classifier(svc,X_train,y_train,X_test,y_test)

# --- Notebook Code Cell ---
accuracy_scores = []
precision_scores = []

for name,clf in clfs.items():
    
    current_accuracy,current_precision = train_classifier(clf, X_train,y_train,X_test,y_test)
    
    print("For ",name)
    print("Accuracy - ",current_accuracy)
    print("Precision - ",current_precision)
    
    accuracy_scores.append(current_accuracy)
    precision_scores.append(current_precision)

# --- Notebook Code Cell ---
performance_df = pd.DataFrame({'Algorithm':clfs.keys(),'Accuracy':accuracy_scores,'Precision':precision_scores}).sort_values('Precision',ascending=False)

# --- Notebook Code Cell ---
performance_df

# --- Notebook Code Cell ---
performance_df1 = pd.melt(performance_df, id_vars = "Algorithm")

# --- Notebook Code Cell ---
performance_df1

# --- Notebook Code Cell ---
sns.catplot(x = 'Algorithm', y='value', 
               hue = 'variable',data=performance_df1, kind='bar',height=5)
plt.ylim(0.5,1.0)
plt.xticks(rotation='vertical')
plt.show()

# --- Notebook Code Cell ---
#model improve
#1.Change the max_features parameter of tfidf

# --- Notebook Code Cell ---
temp_df = pd.DataFrame({'Algorithm':clfs.keys(),'Accuracy_max_ft_3000':accuracy_scores,'Precision_max_ft_3000':precision_scores}).sort_values('Precision_max_ft_3000',ascending=False)

# --- Notebook Code Cell ---
temp_df = pd.DataFrame({'Algorithm':clfs.keys(),'Accuracy_scaling':accuracy_scores,'Precision_scaling':precision_scores}).sort_values('Precision_scaling',ascending=False)

# --- Notebook Code Cell ---

new_df = performance_df.merge(temp_df,on='Algorithm')

# --- Notebook Code Cell ---

new_df_scaled = new_df.merge(temp_df,on='Algorithm')

# --- Notebook Code Cell ---
temp_df = pd.DataFrame({'Algorithm':clfs.keys(),'Accuracy_num_chars':accuracy_scores,'Precision_num_chars':precision_scores}).sort_values('Precision_num_chars',ascending=False)

# --- Notebook Code Cell ---
new_df_scaled.merge(temp_df,on='Algorithm')

# --- Notebook Code Cell ---
# Voting Classifier
svc = SVC(kernel='sigmoid', gamma=1.0,probability=True)
mnb = MultinomialNB()
etc = ExtraTreesClassifier(n_estimators=50, random_state=2)

from sklearn.ensemble import VotingClassifier


# --- Notebook Code Cell ---
voting = VotingClassifier(estimators=[('svm', svc), ('nb', mnb), ('et', etc)],voting='soft')

# --- Notebook Code Cell ---
voting.fit(X_train,y_train)

# --- Notebook Code Cell ---
y_pred = voting.predict(X_test)
print("Accuracy",accuracy_score(y_test,y_pred))
print("Precision",precision_score(y_test,y_pred))

# --- Notebook Code Cell ---
# Applying stacking
estimators=[('svm', svc), ('nb', mnb), ('et', etc)]
final_estimator=RandomForestClassifier()

# --- Notebook Code Cell ---
from sklearn.ensemble import StackingClassifier

# --- Notebook Code Cell ---
clf = StackingClassifier(estimators=estimators, final_estimator=final_estimator)

# --- Notebook Code Cell ---
clf.fit(X_train,y_train)
y_pred = clf.predict(X_test)
print("Accuracy",accuracy_score(y_test,y_pred))
print("Precision",precision_score(y_test,y_pred))

# --- Notebook Code Cell ---
import pickle
with open('vectorizer.pkl', 'wb') as f:
    pickle.dump(tfidf, f)
with open('model.pkl', 'wb') as f:
    pickle.dump(mnb, f)