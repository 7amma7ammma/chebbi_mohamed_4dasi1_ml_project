#!/usr/bin/env python
# coding: utf-8

# # **1. Business Understanding**
# 
# ## **1.1 Context**
# 
# Diabetes is a chronic disease that requires appropriate monitoring and treatment. In hospital settings, inadequate diabetes management may contribute to complications and repeated hospitalizations.
# 
# The dataset contains 10 years of clinical care data, from 1999 to 2008, collected from 130 U.S. hospitals and integrated delivery networks. It contains hospital encounters involving patients diagnosed with diabetes. The included encounters meet several conditions: they are inpatient admissions, involve a diabetes diagnosis, have a length of stay between 1 and 14 days, include laboratory testing, and involve medication administration.
# 
# ## **1.2 Business Problem**
# 
# Hospital readmission is an important issue for both patients and healthcare institutions. Poor management of diabetes during or following hospitalization may increase the risk that a patient returns to the hospital shortly after discharge.
# 
# Early readmission can:
# 
# - increase healthcare and hospital costs;
# - indicate difficulties in diabetes management or follow-up;
# - expose patients to additional complications;
# - negatively affect patient morbidity and mortality.
# 
# Therefore, identifying characteristics associated with early readmission may help hospitals better understand patients who require additional monitoring or intervention.
# 
# ## **1.3 Project Objective**
# 
# The main objective of this project is to analyze hospital encounters involving diabetic patients and determine whether patient and hospitalization characteristics can help identify early hospital readmission within 30 days after discharge.
# 
# The project will address two machine-learning tasks:
# 
# - **Segmentation:** identify groups of hospital encounters with similar patient, treatment, and healthcare-utilization characteristics.
# - **Classification:** predict whether a patient will be readmitted within 30 days of discharge.
# 
# For the classification task, the dataset provides the variable readmitted, with three original categories:
# 
# - **<30:** readmitted within 30 days;
# - **>30:** readmitted after more than 30 days;
# - **NO:** no recorded readmission.
# 
# Because the stated objective of the dataset is early readmission, the classification target can later be transformed into a binary variable distinguishing <30 from the other outcomes.
# 
# ## **1.4 Data Mining Goals**
# 
# The project therefore aims to:
# 
# 1. Explore the characteristics of diabetic hospital encounters.
# 2. Identify data-quality problems such as missing values, unusual values, and inappropriate variable types.
# 3. Prepare and transform the data for machine-learning algorithms.
# 4. Identify meaningful groups of similar hospital encounters through clustering.
# 5. Develop a classification model for early readmission.
# 6. Evaluate and interpret the resulting models.

# # **2. Data Understanding**
# 
# ## **2.1 Dataset Description**
# 
# According to the dataset documentation:
# 
# - **Subject area:** Health and Medicine
# - **Dataset type:** Multivariate
# - **Associated tasks:** Classification and Clustering
# - **Number of instances:** 101,766 hospital encounters
# - **Missing values:** Yes
# - **Sensitive attributes:** Age, gender, and race
# 
# Each observation represents a hospital encounter involving a patient diagnosed with diabetes. The dataset contains demographic, hospital admission, diagnosis, laboratory, medication, previous healthcare utilization, and readmission information.
# 

# ## **2.2 Dataset Structure**
# 
# This section examines the technical structure of the main dataset, including its dimensions, columns, data types, and basic descriptive statistics.
# 

# In[1]:


# Let's import the libraries
import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)
import os
import matplotlib.pyplot as plt
import seaborn as sns
import time
get_ipython().run_line_magic('matplotlib', 'inline')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import OneHotEncoder


# In[2]:


# Read the datasets

df = pd.read_csv("diabetic_data.csv")
ids_mapping = pd.read_csv("IDS_mapping.csv")


# In[3]:


df.columns


# In[4]:


df.head()


# In[5]:


print(df.shape)


# In[6]:


df.info()


# In[7]:


# data decription
df.describe()


# In[8]:


# Numerical and categorical columns
numeric_columns = df.select_dtypes(include=np.number).columns
categorical_columns = df.select_dtypes(include='object').columns

print("Numerical columns:", len(numeric_columns))
print("Categorical columns:", len(categorical_columns))


# ### **Interpretation of Dataset Structure**
# 
# The dataset contains 101,766 rows and 50 columns. The variables are stored as a combination of numerical and object data types. However, the current Python data type does not always represent the analytical type of a variable. For example, some integer variables are categorical identifiers rather than continuous numerical measurements.
# 

# ## **2.3 Variable Description**
# 
# The variables can be grouped according to the type of information they represent:
# 
# - **Identifiers:** `encounter_id`, `patient_nbr`
# - **Demographic variables:** `race`, `gender`, `age`, `weight`
# - **Admission and discharge information:** `admission_type_id`, `discharge_disposition_id`, `admission_source_id`
# - **Hospital stay:** `time_in_hospital`
# - **Laboratory and procedure information:** `num_lab_procedures`, `num_procedures`
# - **Medication information:** `num_medications` and the medication-specific variables
# - **Diagnosis information:** `diag_1`, `diag_2`, `diag_3`, `number_diagnoses`
# - **Previous healthcare utilization:** `number_outpatient`, `number_emergency`, `number_inpatient`
# - **Clinical test results:** `max_glu_serum`, `A1Cresult`
# - **Diabetes treatment indicators:** `change`, `diabetesMed`
# - **Outcome variable:** `readmitted`
# 
# Some variables stored as integers, particularly the admission and discharge ID variables, represent categories rather than numerical quantities.
# 

# ## **2.4 Mapping File Description**
# 
# The `IDS_mapping.csv` file is a reference file used to interpret coded variables in the main dataset. In particular, it provides descriptions for:
# 
# - `admission_type_id`
# - `discharge_disposition_id`
# - `admission_source_id`
# 
# These variables should therefore be interpreted as categorical codes rather than continuous numerical measurements.
# 

# In[9]:


# Examine mapping dataset

ids_mapping.head()


# In[10]:


ids_mapping.tail()


# In[11]:


ids_mapping.shape


# In[12]:


ids_mapping.info()


# In[13]:


ids_mapping.describe()


# In[14]:


# Check missing values
ids_mapping.isnull().sum()


# # **3. Data Exploration**
# 
# This section explores the values, distributions, relationships, and potential data-quality issues present in the raw dataset before any cleaning or transformation is applied.
# 

# ## **3.1 Variable Cardinality and Unique Values**
# 

# In[15]:


df.nunique().sort_values()


# ### **Interpretation of Unique Values**
# 
# The number of unique values reveals several important characteristics of the dataset:
# 
# - **Constant variables:** `citoglipton` and `examide` contain only one unique value and therefore do not provide useful discriminatory information.
# 
# - **Medication variables:** Several medication variables contain only a small number of categories, indicating that they should be treated as categorical variables.
# 
# - **Categorical identifiers:** Although `admission_type_id`, `admission_source_id`, and `discharge_disposition_id` are stored as integers, they represent categories rather than numerical measurements, as confirmed by the mapping file.
# 
# - **Diagnosis variables:** `diag_1`, `diag_2`, and `diag_3` contain several hundred unique values and may require grouping or transformation.
# 
# - **Encounter and patient identifiers:** `encounter_id` is unique for every row, while `patient_nbr` is not, confirming that a patient may have multiple hospital encounters.

# ## **3.2 Target Variable Exploration**
# 

# In[16]:


# Distribution of the target variable
df['readmitted'].value_counts()


# In[17]:


# Target distribution in percentages
df['readmitted'].value_counts(normalize=True) * 100


# ### **Interpretation**
# 
# The `readmitted` variable contains three categories: `NO`, `>30`, and `<30`. The `<30` category is much less frequent than the other two categories, indicating an imbalanced target distribution that should be considered later during classification and model evaluation.
# 

# ## **3.3 Missing Values Exploration**
# 

# In[18]:


# Actual NaN values
df.isnull().sum()


# In[19]:


# Missing values represented by "?"
(df == '?').sum()


# In[20]:


# Percentage of "?" values
missing_percentage = (df == '?').sum() / len(df) * 100
missing_percentage[missing_percentage > 0].sort_values(ascending=False)


# In[21]:


# Create a summary table of missing values represented by "?"

missing_summary = pd.DataFrame({
    'Missing_Count': (df == '?').sum(),
    'Missing_Percentage': ((df == '?').sum() / len(df)) * 100
})

missing_summary = missing_summary[missing_summary['Missing_Count'] > 0]
missing_summary.sort_values('Missing_Percentage', ascending=False)


# ### **Interpretation**
# 
# Missing information is represented in different ways in the dataset. In particular, several categorical variables use `?` rather than standard `NaN` values. The amount of missing information varies by variable, so the appropriate treatment should be decided separately during data preparation.
# 

# ## **3.4 Duplicate Analysis**
# 

# In[22]:


# Duplicate rows
df.duplicated().sum()


# In[23]:


# Duplicate column names
df.columns.duplicated().sum()


# ### **Interpretation**
# No exact duplicate rows were found in the dataset, and there are no duplicated column names. Therefore, no duplicate records or repeated column labels need to be removed at this stage. Repeated values in patient_nbr should not be treated as duplicates because the same patient can have multiple hospital encounters.

# ## **3.5 Patient and Encounter Identifiers**
# 

# In[24]:


# Number of unique patients
df['patient_nbr'].nunique()


# In[25]:


# Compare the number of encounters with the number of unique patients

print("Number of encounters:", df['encounter_id'].nunique())
print("Number of unique patients:", df['patient_nbr'].nunique())


# ### **Interpretation**
# 
# `encounter_id` identifies individual hospital encounters, while `patient_nbr` identifies patients. Since the number of unique patients is lower than the number of encounters, some patients appear in the dataset more than once.
# 

# ## **3.6 Constant Variables**
# 

# In[26]:


# Identify variables with only one non-missing unique value
# Note: nunique() ignores NaN values by default

df.columns[df.nunique() <= 1]


# In[27]:


# Display those variables and their actual values

for col in df.columns[df.nunique() <= 1]:
    print(col, df[col].unique())


# ## Interpretation:
# Since nunique() ignores NaN values by default, some variables appeared constant even though they actually contained one observed category plus missing values.

# In[28]:


# Number of unique values including missing values

df.nunique(dropna=False).sort_values()


# In[29]:


# Identify variables containing exactly one unique value,
# including missing values as a separate category

constant_columns = df.columns[df.nunique(dropna=False) == 1]

constant_columns


# In[30]:


# Display constant variables and their unique values

for col in constant_columns:
    print(col, df[col].unique())


# ### **Interpretation**
# 
# After counting missing values as a separate category, only payer_code is identified as a truly constant variable. It contains only the value "?", which represents missing information in this dataset. Therefore, payer_code provides no usable variation in its current form and does not contribute meaningful information for analysis or modeling. It is a strong candidate for removal during the data-preparation stage.
# 
# Other variables that previously appeared constant were no longer classified as constant once missing values were counted separately, because they contain both an observed value and NaN.
# 

# ## **3.7 Categorical Variable Exploration**
# 

# In[31]:


# Examine the frequency of important categorical variables

categorical_features = [
    'race',
    'gender',
    'age',
    'A1Cresult',
    'max_glu_serum',
    'insulin',
    'change',
    'diabetesMed'
]

for col in categorical_features:
    print(f"\n--- {col} ---")
    print(df[col].value_counts(dropna=False))


# ### **Interpretation**
# 
# The categorical variables contain different numbers of categories and several have uneven category frequencies. Some variables also contain missing or uncommon categories. These patterns will guide the encoding and missing-value treatment decisions made later.
# 

# ## **3.8 Quantitative Variable Exploration**
# 

# In[32]:


# Select the true quantitative variables

quantitative_columns = [
    'time_in_hospital',
    'num_lab_procedures',
    'num_procedures',
    'num_medications',
    'number_outpatient',
    'number_emergency',
    'number_inpatient',
    'number_diagnoses'
]

# Descriptive statistics for quantitative variables
df[quantitative_columns].describe().T


# In[33]:


# Examine skewness of the quantitative variables

df[quantitative_columns].skew().sort_values(ascending=False)


# ### **Interpretation**
# 
# The strongest skewness is observed for number_emergency (17.54), number_outpatient (14.80), and number_inpatient (3.88), indicating that most encounters have few previous visits while a small number have very high values. num_medications, num_procedures, and time_in_hospital are also positively skewed, but less strongly. num_lab_procedures is nearly symmetric, while number_diagnoses is moderately left-skewed. These distributions suggest that some variables may contain extreme values and should be reviewed before modeling.
# 

# ## **3.9 Potential Outliers Using the IQR Method**
# 

# In[34]:


# Identify potential outliers using the IQR rule without removing them

for col in quantitative_columns:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]

    print(
        f"{col}: {len(outliers)} potential outliers "
        f"(lower bound = {lower_bound:.2f}, upper bound = {upper_bound:.2f})"
    )


# ### **Interpretation**
# The IQR method identifies potential outliers in several quantitative variables. number_inpatient has the largest number of flagged observations (1,378), followed by number_emergency (1,177). time_in_hospital has 146 potential outliers above 12 days, while num_medications has 126 observations above 34 medications. Only 14 potential outliers are detected for num_lab_procedures, above 96 procedures. No potential outliers are identified for num_procedures or number_diagnoses using this rule.
# For number_outpatient, number_emergency, and number_inpatient, the IQR upper bound is 0 because at least 75% of encounters have a value of 0. As a result, any positive value is flagged as an outlier by the IQR rule. This does not mean that every non-zero visit count is abnormal or incorrect; it reflects the highly skewed distribution of these variables. These observations should therefore be interpreted carefully rather than automatically removed.

# ## **3.10 Readmission Percentages Within Age Groups**
# 

# In[35]:


# Within each age group, what percentage are NO, >30, and <30?
age_readmission = pd.crosstab(
    df['age'],
    df['readmitted'],
    normalize='index'
) * 100

age_readmission


# ### **Interpretation**
# 
# Using percentages within each age group allows readmission patterns to be compared without being distorted by differences in the total number of encounters in each age category.
# 

# ## **3.11 Correlation Analysis**
# 

# In[36]:


# Select the quantitative variables to include in the correlation analysis

quantitative_columns = [
    'time_in_hospital',
    'num_lab_procedures',
    'num_procedures',
    'num_medications',
    'number_outpatient',
    'number_emergency',
    'number_inpatient',
    'number_diagnoses'
]


# In[37]:


# Calculate the correlation matrix between the selected quantitative variables

correlation_matrix = df[quantitative_columns].corr()

correlation_matrix


# ### **Interpretation**
# 
# The correlation matrix measures the strength and direction of linear relationships between the selected quantitative variables. Categorical identifiers are excluded because their numerical codes do not represent measurable quantities.
# 

# # **4. Data Visualization**
# 
# This section uses graphical methods to visualize the distributions, potential outliers, and relationships identified during the exploratory analysis.
# 

# ## **4.1 Distribution of the Target Variable**
# 

# In[38]:


# Distribution of readmission status

plt.figure(figsize=(7, 5))
sns.countplot(data=df, x='readmitted')
plt.title('Distribution of Readmission Status')
plt.xlabel('Readmission Status')
plt.ylabel('Number of Encounters')
plt.show()


# ## Interpretation:
# The readmitted variable is imbalanced. Approximately 53.9% of encounters correspond to no readmission, 34.9% to readmission after more than 30 days, and only 11.2% to readmission within 30 days. The <30 category is therefore substantially less represented than the other two classes. This may affect classification performance and should be taken into account when selecting evaluation metrics.

# ## **4.2 Age Distribution**
# 

# In[39]:


age_order = [
    '[0-10)', '[10-20)', '[20-30)', '[30-40)', '[40-50)',
    '[50-60)', '[60-70)', '[70-80)', '[80-90)', '[90-100)'
]

plt.figure(figsize=(10, 5))
sns.countplot(data=df, x='age', order=age_order)
plt.title('Distribution of Patient Age Groups')
plt.xlabel('Age Group')
plt.ylabel('Number of Encounters')
plt.xticks(rotation=45)
plt.show()


# ## Interpretation:
# The dataset is concentrated among older patients. The number of encounters increases substantially from the younger age groups and reaches its highest level for patients aged 70–80. The 60–70 and 80–90 groups are also highly represented, while patients under 30 are relatively uncommon. This indicates that the dataset mainly represents middle-aged and older diabetic patients rather than being evenly distributed across all age groups.

# ## **4.3 Gender Distribution**
# 

# In[40]:


plt.figure(figsize=(6, 4))
sns.countplot(data=df, x='gender')
plt.title('Distribution of Gender')
plt.xlabel('Gender')
plt.ylabel('Number of Encounters')
plt.show()


# ## Interpretation:
# The dataset contains more encounters for female patients than for male patients, although the difference is not very large. The Unknown/Invalid category contains very few observations compared with the two main gender categories. This suggests that gender is relatively well recorded, but the rare Unknown/Invalid values should be examined during data cleaning to decide whether they should be retained, grouped, or treated as missing.

# ## **4.4 Race Distribution**
# 

# In[41]:


plt.figure(figsize=(8, 5))
sns.countplot(
    data=df,
    x='race',
    order=df['race'].value_counts().index
)

plt.title('Distribution of Race')
plt.xlabel('Race')
plt.ylabel('Number of Encounters')
plt.xticks(rotation=45)
plt.show()


# ## Interpreation:
# The race variable is strongly imbalanced. Most encounters correspond to patients classified as Caucasian, followed by AfricanAmerican. The remaining categories, including Hispanic, Asian, and Other, are much less frequent. The ? category also appears in the data, indicating missing race information. This imbalance should be considered later because models may learn patterns mainly from the largest racial groups, while the missing category will require preprocessing.

# ## **4.5 Distribution of Time in Hospital**
# 

# In[42]:


plt.figure(figsize=(8, 5))
sns.histplot(data=df, x='time_in_hospital', bins=14)

plt.title('Distribution of Time in Hospital')
plt.xlabel('Number of Days')
plt.ylabel('Frequency')
plt.show()


# ## Interpretation:
# The length of hospital stay is concentrated at the lower end of the range. Most encounters involve stays of approximately 2 to 4 days, while progressively fewer encounters have longer stays. The distribution is therefore right-skewed, with a long tail extending toward the maximum stay of 14 days. Longer hospital stays are relatively uncommon but are still plausible observations and should not automatically be considered errors or outliers.

# ## **4.6 Distribution of Number of Medications**
# 

# In[43]:


plt.figure(figsize=(8, 5))
sns.histplot(data=df, x='num_medications', bins=30)

plt.title('Distribution of Number of Medications')
plt.xlabel('Number of Medications')
plt.ylabel('Frequency')
plt.show()


# ## Interpretation:
# Most hospital encounters involved approximately 10 to 20 medications. The distribution is right-skewed, meaning that encounters involving very high numbers of medications are less common. A small number of encounters include more than 50 medications, which may represent potential outliers and should be investigated further.

# ## **4.7 Distribution of Number of Laboratory Procedures**
# 

# In[44]:


plt.figure(figsize=(8, 5))
sns.histplot(data=df, x='num_lab_procedures', bins=30)

plt.title('Distribution of Number of Laboratory Procedures')
plt.xlabel('Number of Laboratory Procedures')
plt.ylabel('Frequency')
plt.show()


# ## Interpretation:
# The number of laboratory procedures is broadly concentrated between approximately 30 and 70 procedures, with the highest frequencies around 40 to 50. The distribution has a longer right tail, with a small number of encounters involving more than 80 or even 100 laboratory procedures. There is also a noticeable group of encounters with very few laboratory procedures. These extreme values should be examined further, but they may represent legitimate differences in the intensity of hospital care rather than data errors.

# ## **4.8 Boxplot of Number of Medications**
# 

# In[45]:


plt.figure(figsize=(8, 4))
sns.boxplot(data=df, x='num_medications')

plt.title('Boxplot of Number of Medications')
plt.xlabel('Number of Medications')
plt.show()


# ## Interpretation:
# The median number of medications per encounter is around 15, with the middle 50% of observations approximately between 10 and 20 medications. Values above roughly 35 medications are identified by the boxplot as potential outliers, with some encounters involving more than 70 medications. The distribution is therefore right-skewed. These observations should be investigated before deciding whether they represent errors or legitimate encounters involving complex treatment.

# ## **4.9 Boxplot of Laboratory Procedures**
# 

# In[46]:


plt.figure(figsize=(8, 4))
sns.boxplot(data=df, x='num_lab_procedures')

plt.title('Boxplot of Number of Laboratory Procedures')
plt.xlabel('Number of Laboratory Procedures')
plt.show()


# ## Interpretation:
# The median number of laboratory procedures is approximately in the mid-40s, while the middle 50% of encounters appears to fall roughly between 30 and 55 procedures. Most observations remain below approximately 95 procedures, while values above this level are identified as potential outliers. A small number of encounters contain more than 120 laboratory procedures. These high values require further investigation, but they may reflect encounters requiring more intensive testing rather than data errors.

# ## **4.10 Boxplot of Previous Inpatient Visits**
# 

# In[47]:


plt.figure(figsize=(8, 4))
sns.boxplot(data=df, x='number_inpatient')

plt.title('Boxplot of Previous Inpatient Visits')
plt.xlabel('Number of Inpatient Visits')
plt.show()


# ## Interpretation:
# Most encounters have very few previous inpatient visits. The distribution is strongly right-skewed, with the majority of observations concentrated between 0 and 1 previous inpatient visits. Values from approximately 3 visits onward are identified as potential outliers by the boxplot, with some observations reaching more than 20 previous visits. However, these values may represent patients with frequent hospital utilization and should not automatically be removed.

# ## **4.11 Readmission by Age Group**
# 

# In[48]:


plt.figure(figsize=(12, 6))

sns.countplot(
    data=df,
    x='age',
    hue='readmitted',
    order=age_order
)

plt.title('Readmission Status by Age Group')
plt.xlabel('Age Group')
plt.ylabel('Number of Encounters')
plt.xticks(rotation=45)
plt.legend(title='Readmission')
plt.show()


# ## Interpretation:
# The number of encounters increases with age and is highest among patients aged 70–80, followed by the 60–70 and 80–90 age groups. In every age group, NO is the most frequent readmission category, followed by readmission after more than 30 days (>30), while early readmission (<30) is the least frequent. Early readmissions appear more frequently in absolute numbers among older age groups, particularly between ages 60 and 90.

# ## **4.12 Readmission by Gender**
# 

# In[49]:


plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x='gender',
    hue='readmitted'
)

plt.title('Readmission Status by Gender')
plt.xlabel('Gender')
plt.ylabel('Number of Encounters')
plt.legend(title='Readmission')
plt.show()


# ## Interpretation:
# Female encounters are somewhat more numerous than male encounters across all three readmission categories. However, the overall pattern of readmission appears similar for females and males: no readmission is the most frequent outcome, followed by readmission after more than 30 days, while readmission within 30 days is the least frequent. The Unknown/Invalid gender category contains very few observations.

# ## **4.13 Time in Hospital by Readmission Status**
# 

# In[50]:


plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x='readmitted',
    y='time_in_hospital'
)

plt.title('Time in Hospital by Readmission Status')
plt.xlabel('Readmission Status')
plt.ylabel('Time in Hospital (Days)')
plt.show()


# ## Interpretation:
# The distributions of hospital stay duration are fairly similar across the three readmission groups. Encounters without readmission have a median stay of approximately 3 days, while both readmission groups have a median closer to 4 days. The middle 50% of observations extends roughly from 2 to 6 days for all groups. Stays of 13 and 14 days are identified as potential outliers by the boxplots.

# ## **4.14 Previous Inpatient Visits by Readmission Status**
# 

# In[51]:


plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x='readmitted',
    y='number_inpatient'
)

plt.title('Previous Inpatient Visits by Readmission Status')
plt.xlabel('Readmission Status')
plt.ylabel('Number of Previous Inpatient Visits')
plt.show()


# ## Interpretation:
# The NO group is strongly concentrated at 0 previous inpatient visits, with almost no spread in the central 50% of observations. For the >30 group, the middle 50% of observations extends approximately from 0 to 1 previous inpatient visit, while for the <30 group it extends approximately from 0 to 2 visits. The upper whisker also extends farther for the <30 group, reaching about 5 previous inpatient visits, compared with about 2 visits for the >30 group. All three groups contain high-value outliers, reaching approximately 16 visits for NO, 19 for >30, and 21 for <30. Overall, encounters followed by readmission, especially within 30 days, show a wider distribution of previous inpatient visits than encounters with no readmission.

# ## **4.15 Correlation Heatmap**
# 

# In[52]:


# Visualize the correlation matrix using a heatmap

plt.figure(figsize=(10, 7))

sns.heatmap(
    correlation_matrix,
    annot=True,
    fmt='.2f',
    cmap='coolwarm',
    vmin=-1,
    vmax=1
)

plt.title('Correlation Matrix of Quantitative Variables')
plt.show()


# ## Interpretation:
# The correlation heatmap shows that most quantitative variables have weak linear relationships, as most correlation coefficients are close to zero. No pair of variables has a strong correlation.
# 
# The strongest positive correlation is between time_in_hospital and num_medications (r = 0.47). This indicates a moderate tendency for encounters with longer hospital stays to involve a larger number of medications.
# 
# num_procedures and num_medications (r = 0.39) also show a moderate positive correlation, suggesting that encounters involving more procedures also tend to involve more medications.
# 
# time_in_hospital and num_lab_procedures (r = 0.32) show a moderate positive relationship, meaning that longer hospital stays tend to be associated with a greater number of laboratory procedures.
# 
# Smaller positive relationships are observed between num_medications and num_lab_procedures (r = 0.27), number_emergency and number_inpatient (r = 0.27), and num_medications and number_diagnoses (r = 0.26).
# 
# In contrast, previous outpatient, emergency, and inpatient utilization generally have very weak correlations with variables describing the current hospital encounter. For example, the correlations between time_in_hospital and both number_outpatient and number_emergency are approximately −0.01.
# 
# The negative correlations in the matrix are all very small, with the largest negative value only around −0.07. Therefore, there are no meaningful strong negative linear relationships among the selected quantitative variables.
# 
# Overall, the heatmap does not reveal any very highly correlated quantitative variables. This suggests that there is no obvious redundancy among these variables based on linear correlation alone.

# ## **4.16 Missing Values Visualization**
# 

# In[53]:


# Visualize the percentage of missing values represented by "?"

missing_percentage = (df == '?').sum() / len(df) * 100
missing_percentage = missing_percentage[missing_percentage > 0].sort_values(ascending=False)

plt.figure(figsize=(10, 5))
missing_percentage.plot(kind='bar')

plt.title('Percentage of Missing Values by Variable')
plt.xlabel('Variable')
plt.ylabel('Missing Values (%)')
plt.xticks(rotation=45)
plt.show()


# ### **Interpretation**
# 
# This graph highlights which variables contain the largest proportions of missing values. Variables with very high missingness may require a different treatment from variables with only a small proportion of missing observations.
# 

# # **5. Data Preparation**
# 
# The next stage will use the findings from Data Understanding, Data Exploration, and Data Visualization to justify cleaning, transformation, feature engineering, encoding, scaling, and feature-selection decisions.
# 

# In[54]:


# Work on a copy of the original dataframe so the raw data explored above remains untouched
data = df.copy()
print("Starting shape:", data.shape)


# Data should be (re)loaded, so ? is treated as missing but the literal string "None" in max_glu_serum/A1Cresult is not silently converted to NaN (pandas does this by default — but there, "None" means "test not performed", a real category, not missing data):

# In[55]:


df = pd.read_csv('diabetic_data.csv', na_values=['?'], keep_default_na=False, low_memory=False)
data = df.copy()


# In[56]:


missing_pct = data.isnull().mean().sort_values(ascending=False) * 100
print(missing_pct[missing_pct > 0])


# In[57]:


# weight / payer_code: drop (excessive or non-clinically-relevant missingness)
data = data.drop(columns=['weight', 'payer_code'])

# medical_specialty / race: encode missing as their own explicit category
data['medical_specialty'] = data['medical_specialty'].fillna('Missing')
data['race'] = data['race'].fillna('Unknown')

# diag_1 / gender: drop the small number of affected rows
data = data[data['diag_1'].notnull()]
data = data[data['gender'] != 'Unknown/Invalid']

print("Shape after handling missing values:", data.shape)
print("\nRemaining missing values:\n", data.isnull().sum()[data.isnull().sum() > 0])


# # **5.2 Removing Non-Informative Variables**
# 
# 
# 

# In[58]:


medication_columns = ['metformin','repaglinide','nateglinide','chlorpropamide','glimepiride',
    'acetohexamide','glipizide','glyburide','tolbutamide','pioglitazone','rosiglitazone',
    'acarbose','miglitol','troglitazone','tolazamide','examide','citoglipton','insulin',
    'glyburide-metformin','glipizide-metformin','glimepiride-pioglitazone',
    'metformin-rosiglitazone','metformin-pioglitazone']

dominant_share = data[medication_columns].apply(lambda s: s.value_counts(normalize=True).iloc[0])
near_constant_meds = dominant_share[dominant_share > 0.99].index.tolist()
informative_meds = dominant_share[dominant_share <= 0.99].index.tolist()

print("Dominant-category share per medication (sorted):")
print(dominant_share.sort_values(ascending=False))
print("\nMedication columns removed (near-constant, >99% single category):", len(near_constant_meds))
print(near_constant_meds)
print("\nMedication columns kept (informative variation):", len(informative_meds))
print(informative_meds)

data = data.drop(columns=near_constant_meds)
print("\nShape after removing non-informative variables:", data.shape)


# # **5.3 Handling Clinically Invalid Encounters (Death / Hospice)**
# 
# 
# 

# In[59]:


terminal_discharge_codes = [11, 13, 14, 19, 20, 21]  # Expired, or discharged to Hospice

n_before = len(data)
terminal_mask = data['discharge_disposition_id'].isin(terminal_discharge_codes)
print("Encounters ending in death or hospice discharge:", terminal_mask.sum(),
      f"({terminal_mask.mean()*100:.2f}% of the current data)")
print("\nTheir readmitted status (should logically be mostly 'NO'):")
print(data.loc[terminal_mask, 'readmitted'].value_counts())

data = data[~terminal_mask]
print(f"\nRemoved {n_before - len(data)} encounters. Shape now:", data.shape)


# Justification: an encounter ending in death cannot lead to readmission; hospice discharges represent end-of-life care rather than the readmission-risk process being modeled. This mirrors the cleaning approach used in the original study on this dataset (Strack et al., 2014).
# 
# 
# 

# # **5.4 Ensuring Patient-Level Independence**
# 
# 
# 

# In[60]:


n_before = len(data)
data = data.sort_values('encounter_id').drop_duplicates(subset='patient_nbr', keep='first')
print(f"Removed {n_before - len(data)} repeat encounters.")
print("Shape after keeping one encounter per patient:", data.shape)
print("\nTarget distribution after all row-level cleaning:")
print(data['readmitted'].value_counts())
print((data['readmitted'].value_counts(normalize=True) * 100).round(2))


# Justification: 71,518 unique patients vs. 101,766 encounters — some patients appear up to 40 times. Keeping every encounter would violate the independence assumption needed for both clustering and classification, and could leak patient identity across train/test splits. Only the first encounter per patient is kept.

# # **5.5 Feature Engineering**
# 
# 
# 
# 
# 

# # **5.5.1 Binary target**
# 
# 
# 
# 
# 

# In[61]:


data['readmitted_30'] = (data['readmitted'] == '<30').astype(int)
print(data['readmitted_30'].value_counts())
print((data['readmitted_30'].value_counts(normalize=True) * 100).round(2))


# # **5.5.2 Diagnosis grouping**
# 
# 
# 
# 
# 

# In[62]:


def group_diagnosis(code):
    if pd.isnull(code):
        return 'Missing'
    code = str(code)
    if code.startswith('V') or code.startswith('E'):
        return 'Other'
    try:
        val = float(code)
    except ValueError:
        return 'Other'
    if 390 <= val <= 459 or val == 785:
        return 'Circulatory'
    if 460 <= val <= 519 or val == 786:
        return 'Respiratory'
    if 520 <= val <= 579 or val == 787:
        return 'Digestive'
    if 250 <= val < 251:
        return 'Diabetes'
    if 800 <= val <= 999:
        return 'Injury'
    if 710 <= val <= 739:
        return 'Musculoskeletal'
    if 580 <= val <= 629 or val == 788:
        return 'Genitourinary'
    if 140 <= val <= 239:
        return 'Neoplasms'
    return 'Other'

data['diag_1_group'] = data['diag_1'].apply(group_diagnosis)
print(data['diag_1_group'].value_counts())
print((data['diag_1_group'].value_counts(normalize=True) * 100).round(2))


# # **5.5.3 Prior utilization aggregate**
# 
# 
# 
# 
# 

# In[63]:


data['service_utilization'] = (data['number_outpatient'] + data['number_emergency']
                                + data['number_inpatient'])
print(data['service_utilization'].describe())
print("\nEncounters with zero prior utilization:",
      (data['service_utilization'] == 0).sum(),
      f"({(data['service_utilization'] == 0).mean()*100:.1f}%)")


# # **5.5.4 Ordinal age**
# 
# 
# 
# 
# 

# In[64]:


age_midpoints = {
    '[0-10)': 5, '[10-20)': 15, '[20-30)': 25, '[30-40)': 35, '[40-50)': 45,
    '[50-60)': 55, '[60-70)': 65, '[70-80)': 75, '[80-90)': 85, '[90-100)': 95
}
data['age_numeric'] = data['age'].map(age_midpoints)
print(data[['age', 'age_numeric']].drop_duplicates().sort_values('age_numeric'))


# # **5.5.5 Grouping discharge / admission codes**
# 
# 
# 
# 
# 

# In[65]:


def group_discharge(code):
    home_codes = [1, 6, 8]
    transfer_codes = [2, 3, 4, 5, 9, 10, 12, 15, 16, 17, 22, 23, 24, 27, 28, 29, 30]
    if code in home_codes:
        return 'Home'
    elif code in transfer_codes:
        return 'Transferred'
    else:
        return 'Other/Unknown'

def group_admission_source(code):
    referral_codes = [1, 2, 3]
    transfer_codes = [4, 5, 6, 10, 18, 19, 22, 25, 26]
    emergency_codes = [7]
    if code in referral_codes:
        return 'Referral'
    elif code in transfer_codes:
        return 'Transfer'
    elif code in emergency_codes:
        return 'Emergency'
    else:
        return 'Other/Unknown'

def group_admission_type(code):
    if code in [1, 2, 7]:
        return 'Emergency/Urgent'
    elif code == 3:
        return 'Elective'
    else:
        return 'Other/Unknown'

data['discharge_group'] = data['discharge_disposition_id'].apply(group_discharge)
data['admission_source_group'] = data['admission_source_id'].apply(group_admission_source)
data['admission_type_group'] = data['admission_type_id'].apply(group_admission_type)

print(data['discharge_group'].value_counts(normalize=True).round(3) * 100)
print()
print(data['admission_source_group'].value_counts(normalize=True).round(3) * 100)
print()
print(data['admission_type_group'].value_counts(normalize=True).round(3) * 100)


# # **5.5.6 Grouping medical_specialty**
# 
# 
# 
# 
# 

# In[66]:


top_specialties = data['medical_specialty'].value_counts().nlargest(8).index.tolist()
print("Top 8 specialties kept as their own category:", top_specialties)

data['medical_specialty_group'] = data['medical_specialty'].apply(
    lambda x: x if x in top_specialties else ('Missing' if x == 'Missing' else 'Other')
)
print()
print(data['medical_specialty_group'].value_counts(normalize=True).round(3) * 100)


# # **5.6 Outlier Treatment**
# 
# 
# 
# 
# 

# In[67]:


skewed_count_columns = ['number_outpatient', 'number_emergency', 'number_inpatient', 'service_utilization']

print("Skewness before transformation:")
print(data[skewed_count_columns].skew())

for col in skewed_count_columns:
    data[col + '_log'] = np.log1p(data[col])

print("\nSkewness after log1p transformation:")
print(data[[c + '_log' for c in skewed_count_columns]].skew())


# Justification: these "outliers" are genuine, clinically meaningful values (frequent-utilizer patients), not errors — deleting them would bias the model away from the population most relevant to readmission risk. log1p compresses extreme values without discarding any rows.

# # **5.7 Encoding Categorical Variables**
# 
# 
# 
# 
# 

# In[68]:


nominal_columns = ['race', 'gender', 'diag_1_group', 'discharge_group', 'admission_source_group',
    'admission_type_group', 'medical_specialty_group', 'max_glu_serum', 'A1Cresult',
    'change', 'diabetesMed'] + informative_meds

id_and_redundant_columns = ['encounter_id', 'patient_nbr', 'readmitted', 'age', 'diag_1', 'diag_2', 'diag_3',
    'discharge_disposition_id', 'admission_source_id', 'admission_type_id', 'medical_specialty',
    'number_outpatient', 'number_emergency', 'number_inpatient', 'service_utilization']

data_encoded = pd.get_dummies(data, columns=nominal_columns, drop_first=True)
data_encoded = data_encoded.drop(columns=id_and_redundant_columns)

print("Shape before encoding:", data.shape)
print("Shape after one-hot encoding:", data_encoded.shape)


# # **5.8 Feature Scaling**
# 
# 
# 
# 
# 

# In[69]:


from sklearn.preprocessing import StandardScaler

numeric_features = ['time_in_hospital', 'num_lab_procedures', 'num_procedures', 'num_medications',
    'number_diagnoses', 'age_numeric', 'number_outpatient_log', 'number_emergency_log',
    'number_inpatient_log', 'service_utilization_log']

scaler = StandardScaler()
data_scaled = data_encoded.copy()
data_scaled[numeric_features] = scaler.fit_transform(data_encoded[numeric_features])

print("Example of scaled numeric features (first 5 rows):")
print(data_scaled[numeric_features].head())


# # **5.9 Final Prepared Dataset Summary**
# 
# 
# 
# 
# 

# In[70]:


print("Final cleaned dataset (before encoding):", data.shape)
print("Final modeling feature matrix (one-hot encoded, unscaled):", data_encoded.shape)
print("Final modeling feature matrix (scaled numeric features):", data_scaled.shape)
print("\nEncounters removed overall: {:,} -> {:,} ({:.1f}% of the original data retained)".format(
    len(df), len(data), len(data) / len(df) * 100))
print("\nTarget balance in the final cleaned dataset:")
print(data['readmitted_30'].value_counts(normalize=True).round(3) * 100)


# # **5.10 Exporting the Cleaned Dataset**
# 
# 
# 
# 
# 

# In[71]:


data.to_csv('diabetic_data_cleaned.csv', index=False)
data_encoded.to_csv('diabetic_data_encoded.csv', index=False)
print("Exported diabetic_data_cleaned.csv with shape", data.shape)
print("Exported diabetic_data_encoded.csv with shape", data_encoded.shape)


# In[ ]:





# # **6. Segmentation (Clustering)**
# 
# This section applies unsupervised learning to identify natural patient segments based on their clinical activity and healthcare utilization, independent of the readmission label. The goal is to answer a business-relevant question: **can patients be grouped into distinct profiles that help explain differences in readmission risk?**
# 
# The `readmitted_30` target is deliberately excluded from the clustering features, so that any relationship found between the resulting clusters and readmission (Section 6.7) is a genuine post-hoc finding rather than a circular result.

# ## **6.1 Business Question and Feature Selection**
# 
# **Business question:** Can we segment hospital encounters into distinct patient profiles based on clinical activity and prior healthcare utilization?
# 
# **Feature selection rationale:** Only numeric, clinically meaningful features are used, not the one-hot encoded categorical dummies from Section 5.7. KMeans relies on Euclidean distance, which becomes unstable and hard to interpret with many sparse binary (0/1) dimensions — a single categorical variable with several dummy columns would dominate the distance calculation disproportionately compared to a single continuous feature. Restricting clustering to a small set of continuous variables keeps the resulting clusters interpretable.

# In[72]:


cluster_features = [
    'time_in_hospital',
    'num_lab_procedures',
    'num_procedures',
    'num_medications',
    'number_diagnoses',
    'age_numeric',
    'service_utilization_log'
]

X_cluster = data[cluster_features].copy()
print("Shape of clustering feature matrix:", X_cluster.shape)
X_cluster.describe()


# ### Interpretation
# 
# These seven features summarize a patient's clinical profile in one encounter: how long they stayed (`time_in_hospital`), how much medical activity took place (`num_lab_procedures`, `num_procedures`, `num_medications`, `number_diagnoses`), their age (`age_numeric`), and their prior healthcare usage (`service_utilization_log`, already log-transformed in Section 5.6 to address its strong right-skew). These variables are on very different scales (e.g., age in the tens, `num_lab_procedures` up to ~130), so scaling is required before applying a distance-based algorithm.

# ## **6.2 Feature Scaling for Clustering**

# In[73]:


from sklearn.preprocessing import StandardScaler

cluster_scaler = StandardScaler()
X_cluster_scaled = pd.DataFrame(
    cluster_scaler.fit_transform(X_cluster),
    columns=cluster_features,
    index=X_cluster.index
)

X_cluster_scaled.describe()


# ### Justification
# 
# `StandardScaler` is fit directly on the full clustering feature set here, without a train/test split. Unlike Section 7 (Classification), clustering is unsupervised — there is no held-out test set whose independence needs protecting, so this scaling step does not introduce the data-leakage issue discussed for Section 5.8. All seven features now have mean 0 and standard deviation 1, so none of them dominates the distance calculation purely because of its original scale.

# ## **6.3 Determining the Optimal Number of Clusters**
# 
# Two complementary methods are used to choose k, rather than picking a number arbitrarily:
# - **Elbow method**: plots inertia (within-cluster sum of squared distances) against k. The "elbow" point, where adding more clusters stops meaningfully reducing inertia, suggests a good trade-off between simplicity and fit.
# - **Silhouette score**: measures how well-separated clusters are (ranges from -1 to 1, higher is better). Used to confirm the elbow method's suggestion rather than relying on inertia alone, since inertia always decreases as k increases and never has a true minimum.

# In[74]:


from sklearn.cluster import KMeans

k_range = range(2, 11)
inertias = []

for k in k_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_cluster_scaled)
    inertias.append(km.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(list(k_range), inertias, marker='o')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Inertia (Within-Cluster Sum of Squares)')
plt.title('Elbow Method for Optimal k')
plt.xticks(list(k_range))
plt.grid(alpha=0.3)
plt.show()
print("\nInertia by k:")
for k, inertia in zip(k_range, inertias):
    print(f"  k={k}: inertia = {inertia:.1f}")


# In[75]:


from sklearn.metrics import silhouette_score

silhouette_scores = []

for k in k_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_cluster_scaled)
    # sample_size keeps this computationally feasible on ~70k rows
    score = silhouette_score(X_cluster_scaled, labels, sample_size=10000, random_state=42)
    silhouette_scores.append(score)
    print(f"k={k}: silhouette score = {score:.4f}")

plt.figure(figsize=(8, 5))
plt.plot(list(k_range), silhouette_scores, marker='o', color='green')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Silhouette Score')
plt.title('Silhouette Score by Number of Clusters')
plt.xticks(list(k_range))
plt.grid(alpha=0.3)
plt.show()

k_optimal = list(k_range)[silhouette_scores.index(max(silhouette_scores))]
print(f"\nSelected k (highest silhouette score): k = {k_optimal}")


# ### Interpretation
# 
# The inertia values decrease smoothly and steadily from k=2 (399,510) to k=10 (219,833), with no sharp "elbow" bend — the marginal drop per additional cluster shrinks gradually (from a 12.2% reduction between k=2 and k=3, down to a 3.2% reduction between k=9 and k=10) rather than dropping off a cliff at one specific k. This gradual pattern is common with real clinical data, where patient profiles tend to form a continuum of severity/intensity rather than naturally separated groups.
# 
# The silhouette score is more decisive: k=2 achieves the highest score (0.192), noticeably above every other tested value (which cluster around 0.15–0.17). Since the elbow method gives no strong signal on its own, the silhouette score is used as the deciding criterion, and **k=2** is selected.
# 
# It's worth being transparent about this honestly in the presentation: a silhouette score of ~0.19 indicates **weak-to-moderate** cluster separation (scores above ~0.5 would indicate strong, well-isolated clusters). This means the two clusters found are a real but soft distinction — more like two overlapping ends of an intensity spectrum than two cleanly isolated patient populations. This is an expected and defensible limitation given the nature of hospital encounter data, and is stated explicitly rather than overstating how distinct the clusters are.

# ## **6.4 Applying KMeans with the Optimal k**

# In[76]:


kmeans_final = KMeans(n_clusters=k_optimal, random_state=42, n_init=10)
data['cluster'] = kmeans_final.fit_predict(X_cluster_scaled)

cluster_sizes = data['cluster'].value_counts().sort_index()
cluster_pct = data['cluster'].value_counts(normalize=True).sort_index() * 100

print("Cluster sizes:")
for c in cluster_sizes.index:
    print(f"  Cluster {c}: {cluster_sizes[c]:,} encounters ({cluster_pct[c]:.1f}%)")


# ### Interpretation
# 
# The two clusters are moderately imbalanced but both substantial: Cluster 0 contains 44,655 encounters (63.8%) and Cluster 1 contains 25,324 encounters (36.2%). Neither cluster is negligibly small, so both represent meaningful, well-populated patient segments rather than one dominant group and a small residual outlier group. A roughly 64/36 split is reasonable for k=2 and does not suggest a degenerate clustering (e.g., one cluster with only a handful of points).

# ## **6.5 PCA Visualization of Clusters**
# 
# The clustering was performed in 7-dimensional feature space, which cannot be visualized directly. Principal Component Analysis (PCA) is used here purely for visualization: it projects the 7 scaled features onto the 2 directions of greatest variance, allowing the clusters found by KMeans to be plotted and visually inspected for separation. PCA is **not** used to perform the clustering itself — only to display its result.

# In[77]:


from sklearn.decomposition import PCA

pca = PCA(n_components=2, random_state=42)
pca_coords = pca.fit_transform(X_cluster_scaled)

print("Explained variance ratio by component:", pca.explained_variance_ratio_)
print(f"Total variance captured by the first 2 components: {pca.explained_variance_ratio_.sum()*100:.1f}%")

plt.figure(figsize=(9, 7))
scatter = plt.scatter(
    pca_coords[:, 0], pca_coords[:, 1],
    c=data['cluster'], cmap='tab10', s=8, alpha=0.5
)
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.title('Patient Clusters Visualized via PCA (2D Projection)')
plt.colorbar(scatter, label='Cluster')
plt.show()


# ### Interpretation
# 
# The first two principal components capture 46.6% of the total variance (PC1: 29.6%, PC2: 17.1%) — under half of the information in the original 7 features. This means the 2D plot above should be read as a useful but partial summary: some structure from the full feature space is necessarily lost in the projection, and clusters could appear more or less separated in 2D than they truly are in the original 7 dimensions.
# 
# With that caveat in mind, the plot shows the two clusters are **reasonably well separated along the PC1 axis**, with cluster 0 (blue) concentrated on the left and cluster 1 (teal) concentrated on the right, forming two overlapping fan/triangular shapes rather than tight, isolated blobs. There is a visible zone of overlap near PC1 ≈ 0, where points from both clusters mix — consistent with the modest silhouette score (0.19) found in Section 6.3. This confirms the clusters represent a real but soft gradient (likely an underlying "clinical intensity" axis) rather than two sharply distinct patient populations.

# ## **6.6 Cluster Profiling**
# 
# To interpret what each cluster represents, the average value of each original clustering feature is computed per cluster. This translates the abstract cluster numbers into clinically meaningful profiles (e.g., "older patients with high medication counts" vs. "younger patients with low prior utilization").

# In[78]:


cluster_profile = data.groupby('cluster')[cluster_features].mean().round(2)
cluster_profile['n_encounters'] = data['cluster'].value_counts().sort_index()
cluster_profile['pct_of_data'] = (data['cluster'].value_counts(normalize=True).sort_index() * 100).round(1)

cluster_profile


# In[79]:


# Visual comparison of cluster profiles (scaled features, easier to compare shapes across clusters)
cluster_profile_scaled = pd.DataFrame(
    X_cluster_scaled.groupby(data['cluster']).mean(),
    columns=cluster_features
)

plt.figure(figsize=(11, 6))
sns.heatmap(cluster_profile_scaled, annot=True, fmt='.2f', cmap='coolwarm', center=0)
plt.title('Cluster Profiles (Standardized Feature Averages)')
plt.xlabel('Feature')
plt.ylabel('Cluster')
plt.show()


# ### Interpretation
# 
# The cluster profile table and heatmap reveal a clear, consistent pattern: **Cluster 1 is uniformly higher than Cluster 0 on every single feature** (all 7 standardized averages are negative for Cluster 0 and positive for Cluster 1). This is not a mixed profile where one cluster is high on some features and low on others — it is a one-dimensional "intensity" split:
# 
# - **Cluster 0 — Lower-intensity / routine encounters (63.8%, n=44,655):** shorter stays (2.8 days vs. 6.8), fewer lab procedures (36.0 vs. 55.0), fewer procedures (1.0 vs. 2.2), fewer medications (12.0 vs. 22.1), fewer diagnoses (6.6 vs. 8.3), and a slightly younger average age (63.4 vs. 69.0).
# - **Cluster 1 — Higher-intensity / complex-care encounters (36.2%, n=25,324):** roughly double the hospital stay length, ~1.5× more lab procedures, more than double the procedures, ~1.8× more medications, more diagnoses, and an older average age.
# 
# In short, KMeans has recovered a **clinical complexity/intensity gradient**: Cluster 1 groups encounters involving longer, more medically intensive hospital stays for somewhat older patients, while Cluster 0 groups shorter, lower-intensity encounters. This is an interpretable and clinically sensible segmentation, even though the two groups sit on a continuum rather than being sharply distinct (as already noted from the silhouette score and PCA plot).

# ## **6.7 Bonus — Cluster Profiling Against Readmission Rate**
# 
# The clusters above were built **without** using the readmission target. As a bonus analysis, we now check — after the fact — whether the natural patient segments found by KMeans differ in their actual 30-day readmission rate. This connects the unsupervised segmentation back to the business problem defined in Section 1, without making the clustering itself circular.

# In[80]:


readmission_by_cluster = (
    data.groupby('cluster')['readmitted_30']
    .agg(['mean', 'count'])
    .rename(columns={'mean': 'readmission_rate_30d', 'count': 'n_encounters'})
)
readmission_by_cluster['readmission_rate_30d'] = (readmission_by_cluster['readmission_rate_30d'] * 100).round(2)

overall_rate = data['readmitted_30'].mean() * 100
print(f"Overall 30-day readmission rate: {overall_rate:.2f}%\n")
readmission_by_cluster


# In[81]:


plt.figure(figsize=(8, 5))
bars = plt.bar(
    readmission_by_cluster.index.astype(str),
    readmission_by_cluster['readmission_rate_30d'],
    color='steelblue'
)
plt.axhline(overall_rate, color='red', linestyle='--', label=f'Overall rate ({overall_rate:.1f}%)')
plt.xlabel('Cluster')
plt.ylabel('30-Day Readmission Rate (%)')
plt.title('Readmission Rate by Patient Cluster')
plt.legend()
plt.show()


# ### Interpretation
# 
# The two clusters differ meaningfully in their actual 30-day readmission rate, even though readmission was never used to build them:
# 
# - **Cluster 0 (lower-intensity encounters): 7.75%** — below the overall average of 8.98%
# - **Cluster 1 (higher-intensity, complex-care encounters): 11.15%** — about 24% above the overall average, and roughly 1.4× the rate of Cluster 0
# 
# This is the key business finding of the segmentation: **patients whose encounters involve longer stays, more procedures, and more medications (Cluster 1) are readmitted within 30 days noticeably more often than lower-intensity encounters (Cluster 0)**, even though this relationship was discovered purely from clinical activity patterns, not from the readmission label itself. This gives a concrete, actionable recommendation tied back to Section 1's business problem: hospitals could prioritize extra discharge planning and follow-up resources for patients matching the Cluster 1 profile (longer stays, high medication counts, more diagnoses, older age), since this group carries a disproportionate share of early-readmission risk.
# 
# It's worth noting the difference, while real and directionally clear, is moderate in size (7.75% vs. 11.15%) rather than dramatic — consistent with the weak-to-moderate cluster separation already discussed in Section 6.3. This should be presented as a genuine but modest risk-stratification signal, not as a perfect predictor on its own — which is exactly the role clustering plays in this project relative to the supervised classification model built in Section 7.

# ## **6.8 Exporting the Clustered Dataset**
# 
# The exports created in Section 5.10 were written before the clusters existed, so they do not contain the cluster labels. To leave the Section 5 files unchanged, the cleaned dataset **with** the `cluster` column is exported separately here.

# In[82]:


data.to_csv('diabetic_data_clustered.csv', index=False)
print("Exported diabetic_data_clustered.csv with shape", data.shape)
print("'cluster' column present:", 'cluster' in data.columns)
print(data['cluster'].value_counts().sort_index())


# # **7. Classification — predicting 30-day readmission**
# 
# **Task:** predict `readmitted_30` (1 = the patient was readmitted within 30 days of discharge, 0 = otherwise) from patient and hospital-stay characteristics.
# 
# **Algorithms (as assigned):** Decision Tree, Random Forest, K-Nearest Neighbors (KNN) and Support Vector Machine (SVM), compared against a trivial baseline.
# 
# **Builds on Section 5:** this section uses the `data_encoded` DataFrame (one-hot encoded, **unscaled**) created in Section 5.7. If you paste it into the group notebook after Section 5, it reuses `data_encoded` automatically; if you run it alone in Google Colab, it asks you for `diabetic_data.csv` and rebuilds the same DataFrame.

# In[83]:


import os, time, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, RandomizedSearchCV, cross_val_predict, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.inspection import permutation_importance
from sklearn.metrics import (roc_auc_score, average_precision_score, roc_curve, precision_recall_curve,
                             precision_score, recall_score, f1_score, accuracy_score, confusion_matrix,
                             ConfusionMatrixDisplay)

warnings.filterwarnings('ignore')
sns.set_style('whitegrid')
RANDOM_STATE = 42

# ---- Runtime knobs (lower these if Colab feels slow) ----
N_ITER_DT, N_ITER_RF, N_ITER_KNN, N_ITER_SVM = 12, 6, 4, 4
CV_FOLDS = 3
SVM_TRAIN_SIZE = 15000   # SVM with an RBF kernel is too slow on all ~56,000 training rows


# ## **7.0 Data (reuses `data_encoded` from Section 5)**
# 
# The function below only runs when `data_encoded` does not already exist. It is a compact copy of the team's Section 5 steps (5.1–5.7).

# In[84]:


def build_data_encoded(path):
    df = pd.read_csv(path, na_values=['?'], keep_default_na=False, low_memory=False)
    d = df.drop(columns=['weight', 'payer_code']).copy()
    d['medical_specialty'] = d['medical_specialty'].fillna('Missing')
    d['race'] = d['race'].fillna('Unknown')
    d = d[d['diag_1'].notnull()]
    d = d[d['gender'] != 'Unknown/Invalid']

    med_cols = ['metformin','repaglinide','nateglinide','chlorpropamide','glimepiride','acetohexamide',
                'glipizide','glyburide','tolbutamide','pioglitazone','rosiglitazone','acarbose','miglitol',
                'troglitazone','tolazamide','examide','citoglipton','insulin','glyburide-metformin',
                'glipizide-metformin','glimepiride-pioglitazone','metformin-rosiglitazone','metformin-pioglitazone']
    dominant = d[med_cols].apply(lambda s: s.value_counts(normalize=True).iloc[0])
    informative = dominant[dominant <= 0.99].index.tolist()
    d = d.drop(columns=dominant[dominant > 0.99].index.tolist())

    d = d[~d['discharge_disposition_id'].isin([11, 13, 14, 19, 20, 21])]
    d = d.sort_values('encounter_id').drop_duplicates('patient_nbr', keep='first')
    d['readmitted_30'] = (d['readmitted'] == '<30').astype(int)

    def group_diag(code):
        code = str(code)
        if code[0] in 'VE': return 'Other'
        try: v = float(code)
        except ValueError: return 'Other'
        if 390 <= v <= 459 or v == 785: return 'Circulatory'
        if 460 <= v <= 519 or v == 786: return 'Respiratory'
        if 520 <= v <= 579 or v == 787: return 'Digestive'
        if 250 <= v < 251: return 'Diabetes'
        if 800 <= v <= 999: return 'Injury'
        if 710 <= v <= 739: return 'Musculoskeletal'
        if 580 <= v <= 629 or v == 788: return 'Genitourinary'
        if 140 <= v <= 239: return 'Neoplasms'
        return 'Other'
    d['diag_1_group'] = d['diag_1'].apply(group_diag)
    d['service_utilization'] = d[['number_outpatient','number_emergency','number_inpatient']].sum(axis=1)
    d['age_numeric'] = d['age'].map({f'[{i*10}-{i*10+10})': i*10+5 for i in range(10)})
    d['discharge_group'] = d['discharge_disposition_id'].apply(
        lambda c: 'Home' if c in [1,6,8] else ('Transferred' if c in [2,3,4,5,9,10,12,15,16,17,22,23,24,27,28,29,30] else 'Other/Unknown'))
    d['admission_source_group'] = d['admission_source_id'].apply(
        lambda c: 'Referral' if c in [1,2,3] else ('Transfer' if c in [4,5,6,10,18,19,22,25,26] else ('Emergency' if c == 7 else 'Other/Unknown')))
    d['admission_type_group'] = d['admission_type_id'].apply(
        lambda c: 'Emergency/Urgent' if c in [1,2,7] else ('Elective' if c == 3 else 'Other/Unknown'))
    top = d['medical_specialty'].value_counts().nlargest(8).index.tolist()
    d['medical_specialty_group'] = d['medical_specialty'].apply(
        lambda x: x if x in top else ('Missing' if x == 'Missing' else 'Other'))
    for c in ['number_outpatient', 'number_emergency', 'number_inpatient', 'service_utilization']:
        d[c + '_log'] = np.log1p(d[c])

    nominal = ['race','gender','diag_1_group','discharge_group','admission_source_group','admission_type_group',
               'medical_specialty_group','max_glu_serum','A1Cresult','change','diabetesMed'] + informative
    redundant = ['encounter_id','patient_nbr','readmitted','age','diag_1','diag_2','diag_3',
                 'discharge_disposition_id','admission_source_id','admission_type_id','medical_specialty',
                 'number_outpatient','number_emergency','number_inpatient','service_utilization']
    enc = pd.get_dummies(d, columns=nominal, drop_first=True).drop(columns=redundant)
    return enc

if 'data_encoded' in globals() and 'readmitted_30' in data_encoded.columns:
    print("Using the `data_encoded` DataFrame already created in the group notebook.")
else:
    path = 'diabetic_data.csv'
    if not os.path.exists(path):
        try:
            from google.colab import files
            print("Please upload diabetic_data.csv"); files.upload()
        except ImportError:
            raise FileNotFoundError("Put diabetic_data.csv next to this notebook.")
    data_encoded = build_data_encoded(path)

print("data_encoded shape:", data_encoded.shape)


# ## **7.1 Features and target**
# 
# `readmitted_30` is the **target** and must not be in the feature matrix. All other columns in `data_encoded` are already numeric (one-hot encoded), and none of them is an identifier or the original `readmitted` column (these were dropped in Section 5.7).
# 
# **Important:** we use the **unscaled** `data_encoded`, not `data_scaled` from Section 5.8. `data_scaled` was standardized on the whole dataset *before* any train/test split, which lets test-set statistics leak into the training data. Here, scaling is done **inside a pipeline** so it is learned on training data only (and only for KNN and SVM, the two distance-based algorithms; trees do not need scaling).

# In[85]:


numeric_features = ['time_in_hospital', 'num_lab_procedures', 'num_procedures', 'num_medications',
                    'number_diagnoses', 'age_numeric', 'number_outpatient_log', 'number_emergency_log',
                    'number_inpatient_log', 'service_utilization_log']

y = data_encoded['readmitted_30'].astype(int)
X = data_encoded.drop(columns=['readmitted_30']).astype(float)

print("X shape:", X.shape, "| y shape:", y.shape)
print("Any missing values in X:", bool(X.isnull().any().any()))
print("\nTarget distribution:")
print(pd.DataFrame({'count': y.value_counts(), 'percent': (y.value_counts(normalize=True) * 100).round(2)}))


# ## **7.2 Train / test split**
# 
# A stratified 80/20 split keeps the ~9% positive rate in both parts. The **test set is not touched** until the final evaluation: hyperparameters and decision thresholds are chosen using cross-validation on the training set only.

# In[86]:


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)

print(f"Train: {X_train.shape[0]:,} rows ({y_train.mean() * 100:.2f}% positive)")
print(f"Test : {X_test.shape[0]:,} rows ({y_test.mean() * 100:.2f}% positive)")


# ## **7.3 Evaluation strategy for an imbalanced target**
# 
# Only about 9% of patients are readmitted early, so a model that **always predicts "no readmission"** is ~91% accurate while being useless. We therefore do **not** use accuracy as the main metric:
# 
# - **ROC-AUC:** how well the model ranks positives above negatives (0.5 = random).
# - **PR-AUC (average precision):** the most informative score when the positive class is rare; a random model scores ≈ the positive rate (~0.09).
# - **Recall / Precision / F1 of the positive class:** how many early readmissions are caught, and how many alarms are false.
# 
# Hyperparameters are tuned with `RandomizedSearchCV` using PR-AUC as the criterion. Then, the **decision threshold** is chosen on out-of-fold training predictions (maximizing F1 of the positive class) instead of using the default 0.5, which is a poor cutoff for a 9% class.

# In[87]:


cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
cv_oof = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

def scaled(estimator):
    """Scale only the continuous columns (fit on training data inside the pipeline); keep the 0/1 dummies unchanged."""
    pre = ColumnTransformer([('num', StandardScaler(), numeric_features)], remainder='passthrough')
    return Pipeline([('prep', pre), ('model', estimator)])

def get_scores(model, X_):
    return model.predict_proba(X_)[:, 1] if hasattr(model, 'predict_proba') else model.decision_function(X_)

def best_f1_threshold(y_true, scores):
    p, r, t = precision_recall_curve(y_true, scores)
    f1 = 2 * p[:-1] * r[:-1] / (p[:-1] + r[:-1] + 1e-12)
    i = np.argmax(f1)
    return t[i], f1[i]

results, fitted = {}, {}

def evaluate(name, model, X_tr, y_tr, tune_time=None, best_params=None, cv_pr_auc=None):
    """Pick the threshold on out-of-fold TRAIN scores, then evaluate once on the untouched TEST set."""
    method = 'predict_proba' if hasattr(model, 'predict_proba') else 'decision_function'
    oof = cross_val_predict(model, X_tr, y_tr, cv=cv_oof, method=method, n_jobs=-1)
    oof = oof[:, 1] if oof.ndim == 2 else oof
    thr, _ = best_f1_threshold(y_tr, oof)

    s = get_scores(model, X_test)
    pred_default = model.predict(X_test)
    pred_tuned = (s >= thr).astype(int)
    results[name] = {
        'ROC-AUC': roc_auc_score(y_test, s),
        'PR-AUC': average_precision_score(y_test, s),
        'Accuracy (default)': accuracy_score(y_test, pred_default),
        'Recall (default)': recall_score(y_test, pred_default),
        'Precision (default)': precision_score(y_test, pred_default, zero_division=0),
        'F1 (default)': f1_score(y_test, pred_default),
        'Recall (tuned thr.)': recall_score(y_test, pred_tuned),
        'Precision (tuned thr.)': precision_score(y_test, pred_tuned, zero_division=0),
        'F1 (tuned thr.)': f1_score(y_test, pred_tuned),
        'threshold': thr, 'CV PR-AUC (train)': cv_pr_auc, 'tuning time (s)': tune_time, 'best params': best_params,
    }
    fitted[name] = {'model': model, 'scores': s, 'pred_tuned': pred_tuned, 'threshold': thr}

def tune(name, pipeline, param_dist, n_iter, X_tr, y_tr):
    t0 = time.time()
    search = RandomizedSearchCV(pipeline, param_dist, n_iter=n_iter, scoring='average_precision',
                                cv=cv, random_state=RANDOM_STATE, n_jobs=-1, refit=True)
    search.fit(X_tr, y_tr)
    dt = time.time() - t0
    print(f"{name}: tuning done in {dt:.0f}s | best CV PR-AUC = {search.best_score_:.4f}")
    print("  best params:", search.best_params_)
    return search.best_estimator_, dt, search.best_params_, search.best_score_


# ## **7.4 Baseline (Dummy classifier)**
# 
# The reference every real model must beat.

# In[88]:


dummy = DummyClassifier(strategy='prior').fit(X_train, y_train)
s = dummy.predict_proba(X_test)[:, 1]
pred = dummy.predict(X_test)
results['Baseline (always "no")'] = {
    'ROC-AUC': roc_auc_score(y_test, s), 'PR-AUC': average_precision_score(y_test, s),
    'Accuracy (default)': accuracy_score(y_test, pred), 'Recall (default)': recall_score(y_test, pred),
    'Precision (default)': precision_score(y_test, pred, zero_division=0), 'F1 (default)': f1_score(y_test, pred)}
pd.DataFrame(results).T[['Accuracy (default)', 'Recall (default)', 'ROC-AUC', 'PR-AUC']].round(4)


# **Interpretation:** a model that always answers "no readmission" reaches **91.0% accuracy** but catches **0%** of early readmissions (recall = 0). Its PR-AUC (0.090) is simply the positive rate. This is why accuracy is not used to rank the models: the real models must beat **ROC-AUC 0.5** and **PR-AUC 0.09**.

# ## **7.5 Decision Tree**
# 
# An interpretable model that learns if/then rules. Without limits a tree memorizes the training data, so depth and leaf size are tuned. `class_weight='balanced'` makes errors on the rare positive class count more.

# In[89]:


dt_model, t_, bp_, cvs_ = tune(
    'Decision Tree', DecisionTreeClassifier(class_weight='balanced', random_state=RANDOM_STATE),
    {'max_depth': [3, 4, 5, 6, 8, 10, 15], 'min_samples_leaf': [20, 50, 100, 200, 400],
     'criterion': ['gini', 'entropy']}, N_ITER_DT, X_train, y_train)
evaluate('Decision Tree', dt_model, X_train, y_train, t_, bp_, cvs_)
pd.DataFrame(results).T.loc[['Decision Tree'], ['ROC-AUC', 'PR-AUC', 'Recall (default)', 'Precision (default)', 'Recall (tuned thr.)', 'Precision (tuned thr.)', 'F1 (tuned thr.)']].round(4)


# ## **7.6 Random Forest**
# 
# Many decorrelated trees averaged together: usually much more stable than one tree.

# In[90]:


rf_model, t_, bp_, cvs_ = tune(
    'Random Forest', RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=RANDOM_STATE),
    {'max_depth': [8, 12, 16, None], 'min_samples_leaf': [5, 10, 20, 50],
     'max_features': ['sqrt', 0.3], 'class_weight': ['balanced', 'balanced_subsample']},
    N_ITER_RF, X_train, y_train)
evaluate('Random Forest', rf_model, X_train, y_train, t_, bp_, cvs_)
pd.DataFrame(results).T.loc[['Random Forest'], ['ROC-AUC', 'PR-AUC', 'Recall (default)', 'Precision (default)', 'Recall (tuned thr.)', 'Precision (tuned thr.)', 'F1 (tuned thr.)']].round(4)


# ## **7.7 K-Nearest Neighbors (KNN)**
# 
# Predicts from the most similar training patients. It is distance-based, so continuous features are **scaled inside the pipeline**. KNN has no `class_weight`, so it tends to predict the majority class; the tuned threshold (7.10) corrects for that.

# In[91]:


knn_model, t_, bp_, cvs_ = tune(
    'KNN', scaled(KNeighborsClassifier(n_jobs=-1)),
    {'model__n_neighbors': [15, 31, 51, 101], 'model__weights': ['uniform', 'distance'],
     'model__p': [1, 2]}, N_ITER_KNN, X_train, y_train)
evaluate('KNN', knn_model, X_train, y_train, t_, bp_, cvs_)
pd.DataFrame(results).T.loc[['KNN'], ['ROC-AUC', 'PR-AUC', 'Recall (default)', 'Precision (default)', 'Recall (tuned thr.)', 'Precision (tuned thr.)', 'F1 (tuned thr.)']].round(4)


# ## **7.8 Support Vector Machine (SVM)**
# 
# An RBF-kernel SVM finds a non-linear boundary between the two classes. Its training time grows roughly with the **square** of the number of rows, so it is trained on a **stratified subsample of 15,000** training rows (the test set is the same as for all other models). Continuous features are scaled inside the pipeline and `class_weight='balanced'` is used. Scores come from the SVM's decision function (no slow probability calibration needed for ROC-AUC, PR-AUC or thresholding).

# In[92]:


X_svm, _, y_svm, _ = train_test_split(X_train, y_train, train_size=SVM_TRAIN_SIZE,
                                      stratify=y_train, random_state=RANDOM_STATE)
print(f"SVM training subsample: {len(X_svm):,} rows ({y_svm.mean() * 100:.2f}% positive)")

svm_model, t_, bp_, cvs_ = tune(
    'SVM', scaled(SVC(kernel='rbf', class_weight='balanced', cache_size=1000)),
    {'model__C': [0.1, 1, 10], 'model__gamma': ['scale', 0.01, 0.003]},
    N_ITER_SVM, X_svm, y_svm)
evaluate('SVM', svm_model, X_svm, y_svm, t_, bp_, cvs_)
pd.DataFrame(results).T.loc[['SVM'], ['ROC-AUC', 'PR-AUC', 'Recall (default)', 'Precision (default)', 'Recall (tuned thr.)', 'Precision (tuned thr.)', 'F1 (tuned thr.)']].round(4)


# ## **7.9 Model comparison (test set)**

# In[93]:


cols = ['ROC-AUC', 'PR-AUC', 'Recall (default)', 'Precision (default)', 'F1 (default)',
        'Recall (tuned thr.)', 'Precision (tuned thr.)', 'F1 (tuned thr.)', 'threshold', 'tuning time (s)']
comparison = pd.DataFrame(results).T[cols].astype(float).round(4)
comparison = comparison.sort_values('PR-AUC', ascending=False)
display(comparison)
print("Positive rate in the test set (= PR-AUC of a random model): %.4f" % y_test.mean())


# In[94]:


fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
for name in fitted:
    s = fitted[name]['scores']
    fpr, tpr, _ = roc_curve(y_test, s)
    p, r, _ = precision_recall_curve(y_test, s)
    axes[0].plot(fpr, tpr, label=f"{name} (AUC = {results[name]['ROC-AUC']:.3f})")
    axes[1].plot(r, p, label=f"{name} (AP = {results[name]['PR-AUC']:.3f})")
axes[0].plot([0, 1], [0, 1], 'k--', label='Random')
axes[0].set_xlabel('False positive rate'); axes[0].set_ylabel('True positive rate'); axes[0].set_title('ROC curves (test set)')
axes[1].axhline(y_test.mean(), color='k', linestyle='--', label=f'Random ({y_test.mean():.3f})')
axes[1].set_xlabel('Recall'); axes[1].set_ylabel('Precision'); axes[1].set_title('Precision-Recall curves (test set)')
for ax in axes: ax.legend(fontsize=9)
plt.tight_layout(); plt.show()


# ### Interpretation
# 
# - **All four models beat the baseline, but only modestly.** ROC-AUC is between 0.60 and 0.64 and PR-AUC between 0.138 and 0.159, against 0.090 for a random model (about 1.5–1.8× better). Early readmission is hard to predict from these administrative and clinical variables.
# - **Random Forest is the best model** on both ROC-AUC (0.636) and PR-AUC (0.159), followed by SVM (0.626 / 0.150), Decision Tree (0.617 / 0.147) and KNN (0.599 / 0.138).
# - **The top three are close.** The gaps among Random Forest, SVM and Decision Tree are about 0.01 in PR-AUC, the curves overlap heavily, and we did not run a significance test on a single test split (1,257 positive cases). So we describe Random Forest as *slightly* better, not clearly better.
# - **At the tuned threshold, F1 is about 0.22** for Random Forest, SVM and Decision Tree, and 0.195 for KNN.
# - **KNN has no `class_weight`**, so at the default 0.5 cutoff it predicts *no* positives at all (recall = 0). The tuned threshold (≈0.10) fixes this, which shows why threshold tuning matters on imbalanced data.
# - **Cost vs. benefit:** the Decision Tree took about 10 s to tune and is fully interpretable, yet it is only ~0.01 PR-AUC behind the Random Forest (262 s). Tuning times come from a single-core machine, so they will differ in Colab. The SVM was trained on only 15,000 rows, so its result is not directly comparable with models trained on ~56,000.

# ## **7.10 Confusion matrices at the tuned threshold**
# 
# Each model's threshold was chosen on **training** out-of-fold scores (to maximize F1 of the positive class) and then applied once to the test set.

# In[95]:


names = list(fitted.keys())
fig, axes = plt.subplots(1, len(names), figsize=(4.6 * len(names), 4.3))
for ax, name in zip(np.atleast_1d(axes), names):
    cm = confusion_matrix(y_test, fitted[name]['pred_tuned'])
    ConfusionMatrixDisplay(cm, display_labels=['No <30', 'Readmit <30']).plot(ax=ax, colorbar=False, values_format='d', cmap='Blues')
    ax.set_title(f"{name}\nthr = {fitted[name]['threshold']:.3f}")
plt.tight_layout(); plt.show()


# ### Interpretation
# 
# Out of 1,257 early readmissions in the test set, the models at their tuned thresholds catch roughly **39–41%** (Random Forest 492, Decision Tree and SVM 518) and KNN catches **51%** (637). The price is many false alarms: **about 5–6 false alarms per true catch** for Random Forest, Decision Tree and SVM (precision ≈ 15%), and about 7 for KNN (precision ≈ 12%).
# 
# For example, the Random Forest flags about 22% of patients, and about 16% of the flagged group is readmitted early, compared with 9% overall (≈1.7× the base rate). The models are useful for **prioritizing** patients for follow-up, but they are not accurate enough to decide anything about an individual patient. A hospital that prefers catching more cases could lower the threshold and accept more false alarms; the F1-optimal threshold used here is only one reasonable choice.

# ## **7.11 What drives the predictions?**
# 
# Two views from the Random Forest: the built-in impurity importance, and **permutation importance** on the test set (how much PR-AUC drops when one feature is shuffled; less biased toward high-cardinality features).

# In[96]:


rf = fitted['Random Forest']['model']
imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)

sample = X_test.sample(6000, random_state=RANDOM_STATE)
perm = permutation_importance(rf, sample, y_test.loc[sample.index], scoring='average_precision',
                              n_repeats=3, random_state=RANDOM_STATE, n_jobs=-1)
perm_imp = pd.Series(perm.importances_mean, index=X.columns).sort_values(ascending=False)

fig, axes = plt.subplots(1, 2, figsize=(15, 6))
imp.head(15)[::-1].plot(kind='barh', ax=axes[0], color='steelblue'); axes[0].set_title('Random Forest: impurity importance (top 15)')
perm_imp.head(15)[::-1].plot(kind='barh', ax=axes[1], color='darkorange'); axes[1].set_title('Permutation importance on test sample (top 15)')
plt.tight_layout(); plt.show()


# In[97]:


# A small, readable tree (depth 3) just to *see* the kind of rules the data supports
small_tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=200, class_weight='balanced',
                                    random_state=RANDOM_STATE).fit(X_train, y_train)
plt.figure(figsize=(18, 7))
plot_tree(small_tree, feature_names=X.columns, class_names=['No <30', 'Readmit <30'],
          filled=True, rounded=True, fontsize=8, proportion=True)
plt.title('Illustrative decision tree (max depth 3)')
plt.show()


# ### Interpretation
# 
# The two importance charts **disagree, and that is informative**:
# 
# - **Impurity importance** (left) ranks continuous variables with many distinct values (lab procedures, medications, length of stay) first. This is a known bias of tree-based importance: such variables offer many split points whether or not they truly help predictions.
# - **Permutation importance on the test set** (right) is more reliable. It shows that the strongest drivers are **being transferred to another facility after discharge** (`discharge_group_Transferred`), **prior inpatient visits** (`number_inpatient_log`), **total prior utilization**, and **age**, followed by the number of diagnoses.
# 
# This is consistent with the clustering in Section 6, where the highest-risk segment was the group with heavy prior healthcare use. The illustrative depth-3 tree also splits first on discharge transfer, then on prior inpatient visits. (The class proportions shown in its nodes are weighted by `class_weight='balanced'`, so they are not the real readmission rates.)
# 
# These are **associations, not causes**, and correlated variables share importance between them.

# ## **7.12 Conclusion and limitations**
# 
# **Conclusion.** Random Forest gave the best results (ROC-AUC 0.636, PR-AUC 0.159), slightly ahead of SVM and Decision Tree, with KNN last. However, all four models are only modestly better than random: 30-day readmission is difficult to predict from this data. The most useful signals are discharge to another facility, prior inpatient visits and overall prior healthcare use, which agrees with the clustering results.
# 
# **Limitations**
# - The performance gap between the top three models is small and was not statistically tested (single train/test split, 1,257 positive test cases).
# - The SVM was trained on a 15,000-row subsample, and every search used few random iterations to keep the runtime reasonable, so the results could improve with more tuning.
# - KNN has no class weighting, so it depends entirely on threshold tuning.
# - Only each patient's first encounter is used, so the results describe first admissions, not repeated visits.
# - The F1-optimal threshold is one possible choice; the right trade-off between missed cases and false alarms depends on the hospital's costs.
# 
# **Possible next steps:** gradient boosting (`HistGradientBoostingClassifier`), SMOTE applied *inside* the cross-validation folds, adding the Section 6 cluster label as an extra feature (fitted on training data only), and bootstrap confidence intervals for the metrics.

# In[98]:


import joblib, json

# Best model = top row of the comparison table from 7.9 (sorted by PR-AUC)
best_name  = comparison.index[0]                  # 'Random Forest'
best_model = fitted[best_name]['model']
best_thr   = float(fitted[best_name]['threshold'])

artifact = {
    'model': best_model,
    'threshold': best_thr,                 # tuned decision threshold (not 0.5)
    'feature_columns': list(X.columns),    # exact column order used in training
    'numeric_features': numeric_features,
    'model_name': best_name,
    'test_metrics': results[best_name],
}
joblib.dump(artifact, 'best_readmission_model.pkl')
print(f"Saved {best_name} | threshold = {best_thr:.3f}")


# In[ ]:




