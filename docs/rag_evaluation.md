# Retrieval evaluation (generated)

Corpus: 27 documents, 993 passages.
Relevance is judged by document topic. The question set is small and written by the team.

## Ranking on test questions
| method | questions | hit@1 | hit@4 | mrr |
|---|---|---|---|---|
| semantic | 14 | 0.929 | 1.0 | 0.952 |
| keyword baseline | 14 | 0.857 | 1.0 | 0.917 |

## Refusing out-of-scope questions (threshold chosen on dev, measured on test)
| method | threshold_from_dev | in_scope_answered | out_of_scope_refused | balanced_accuracy |
|---|---|---|---|---|
| semantic | 0.658 | 1.0 | 1.0 | 1.0 |
| keyword baseline | 0.16 | 0.5 | 0.0 | 0.25 |

## Every question
| method | split | question | expected | rank | top_score |
|---|---|---|---|---|---|
| semantic | dev | How is acute kidney injury after surgery defined using serum creatinine? | kidney | 1 | 0.88 |
| semantic | dev | What factors increase the risk of kidney injury following an operation? | kidney | 1 | 0.823 |
| semantic | test | Which markers help detect early renal damage in surgical patients? | kidney | 1 | 0.807 |
| semantic | test | Why does a fall in urine output matter after surgery? | kidney | 1 | 0.719 |
| semantic | dev | What are the consequences of anemia after surgery? | blood | 1 | 0.798 |
| semantic | dev | How is blood loss related to low hemoglobin in the postoperative period? | blood | 3 | 0.775 |
| semantic | test | What are the risks associated with red cell transfusion around surgery? | blood | 1 | 0.833 |
| semantic | test | How common is postoperative anemia? | blood | 1 | 0.804 |
| semantic | dev | What causes a low platelet count after surgery? | coagulation | 1 | 0.805 |
| semantic | dev | Which laboratory tests assess clotting problems around an operation? | coagulation | 1 | 0.791 |
| semantic | test | Why can coagulopathy develop during major surgery? | coagulation | 1 | 0.764 |
| semantic | test | When does thrombocytopenia suggest a serious problem after an operation? | coagulation | 1 | 0.857 |
| semantic | dev | Why does sodium fall after surgery? | electrolytes | 1 | 0.729 |
| semantic | dev | What are the dangers of high potassium in surgical patients? | electrolytes | 4 | 0.698 |
| semantic | test | How can calcium levels change after an operation? | electrolytes | 1 | 0.752 |
| semantic | test | Which electrolyte disorders are frequent in the postoperative period? | electrolytes | 1 | 0.778 |
| semantic | dev | What causes jaundice after surgery? | liver | 3 | 0.763 |
| semantic | dev | How is liver failure after liver resection recognised? | liver | 1 | 0.812 |
| semantic | test | Why does bilirubin rise in postoperative patients? | liver | 3 | 0.716 |
| semantic | test | What predicts hepatic dysfunction following an operation? | liver | 1 | 0.813 |
| semantic | dev | How does stress raise blood sugar after surgery? | glucose | 1 | 0.832 |
| semantic | dev | What complications are linked to high glucose around an operation? | glucose | 1 | 0.809 |
| semantic | test | How often should glucose be checked in surgical patients? | glucose | 1 | 0.807 |
| semantic | test | Why are patients without diabetes sometimes hyperglycemic after surgery? | glucose | 1 | 0.823 |
| semantic | dev | How can early warning scores detect deterioration after surgery? | monitoring | 1 | 0.805 |
| semantic | dev | Which vital signs should be watched in the postoperative ward? | monitoring | 1 | 0.775 |
| semantic | test | What is the role of continuous monitoring after an operation? | monitoring | 1 | 0.762 |
| semantic | test | Why are signs of deterioration missed in surgical wards? | monitoring | 1 | 0.753 |
| semantic | dev | What is the capital city of Japan? | out of scope | - | 0.478 |
| semantic | test | How do I configure a Docker network? | out of scope | - | 0.507 |
| semantic | dev | What is the best treatment for seasonal hay fever? | out of scope | - | 0.6 |
| semantic | test | How are braces adjusted in orthodontics? | out of scope | - | 0.585 |
| semantic | dev | Which vaccine schedule applies to newborn babies? | out of scope | - | 0.618 |
| semantic | test | How is a sprained ankle rehabilitated in athletes? | out of scope | - | 0.639 |
| semantic | dev | What are the rules of chess castling? | out of scope | - | 0.551 |
| semantic | test | How is autism assessed in preschool children? | out of scope | - | 0.614 |
| semantic | dev | How do solar panels produce electricity? | out of scope | - | 0.53 |
| semantic | test | What causes migraine headaches in young adults? | out of scope | - | 0.581 |
| semantic | dev | How can I improve my sleep during exams? | out of scope | - | 0.602 |
| semantic | test | What are the stages of tooth decay? | out of scope | - | 0.606 |
| keyword baseline | dev | How is acute kidney injury after surgery defined using serum creatinine? | kidney | 1 | 0.337 |
| keyword baseline | dev | What factors increase the risk of kidney injury following an operation? | kidney | 1 | 0.167 |
| keyword baseline | test | Which markers help detect early renal damage in surgical patients? | kidney | 1 | 0.182 |
| keyword baseline | test | Why does a fall in urine output matter after surgery? | kidney | 1 | 0.205 |
| keyword baseline | dev | What are the consequences of anemia after surgery? | blood | 1 | 0.245 |
| keyword baseline | dev | How is blood loss related to low hemoglobin in the postoperative period? | blood | 1 | 0.305 |
| keyword baseline | test | What are the risks associated with red cell transfusion around surgery? | blood | 1 | 0.264 |
| keyword baseline | test | How common is postoperative anemia? | blood | 1 | 0.258 |
| keyword baseline | dev | What causes a low platelet count after surgery? | coagulation | 1 | 0.251 |
| keyword baseline | dev | Which laboratory tests assess clotting problems around an operation? | coagulation | 1 | 0.153 |
| keyword baseline | test | Why can coagulopathy develop during major surgery? | coagulation | 2 | 0.129 |
| keyword baseline | test | When does thrombocytopenia suggest a serious problem after an operation? | coagulation | 1 | 0.157 |
| keyword baseline | dev | Why does sodium fall after surgery? | electrolytes | 1 | 0.117 |
| keyword baseline | dev | What are the dangers of high potassium in surgical patients? | electrolytes | 1 | 0.132 |
| keyword baseline | test | How can calcium levels change after an operation? | electrolytes | 3 | 0.157 |
| keyword baseline | test | Which electrolyte disorders are frequent in the postoperative period? | electrolytes | 1 | 0.183 |
| keyword baseline | dev | What causes jaundice after surgery? | liver | 1 | 0.175 |
| keyword baseline | dev | How is liver failure after liver resection recognised? | liver | 1 | 0.202 |
| keyword baseline | test | Why does bilirubin rise in postoperative patients? | liver | 1 | 0.127 |
| keyword baseline | test | What predicts hepatic dysfunction following an operation? | liver | 1 | 0.137 |
| keyword baseline | dev | How does stress raise blood sugar after surgery? | glucose | 1 | 0.163 |
| keyword baseline | dev | What complications are linked to high glucose around an operation? | glucose | 2 | 0.176 |
| keyword baseline | test | How often should glucose be checked in surgical patients? | glucose | 1 | 0.131 |
| keyword baseline | test | Why are patients without diabetes sometimes hyperglycemic after surgery? | glucose | 1 | 0.155 |
| keyword baseline | dev | How can early warning scores detect deterioration after surgery? | monitoring | 1 | 0.271 |
| keyword baseline | dev | Which vital signs should be watched in the postoperative ward? | monitoring | 1 | 0.306 |
| keyword baseline | test | What is the role of continuous monitoring after an operation? | monitoring | 1 | 0.175 |
| keyword baseline | test | Why are signs of deterioration missed in surgical wards? | monitoring | 1 | 0.298 |
| keyword baseline | dev | What is the capital city of Japan? | out of scope | - | 0.128 |
| keyword baseline | test | How do I configure a Docker network? | out of scope | - | 0.172 |
| keyword baseline | dev | What is the best treatment for seasonal hay fever? | out of scope | - | 0.158 |
| keyword baseline | test | How are braces adjusted in orthodontics? | out of scope | - | 0.166 |
| keyword baseline | dev | Which vaccine schedule applies to newborn babies? | out of scope | - | 0.083 |
| keyword baseline | test | How is a sprained ankle rehabilitated in athletes? | out of scope | - | 0.17 |
| keyword baseline | dev | What are the rules of chess castling? | out of scope | - | 0.152 |
| keyword baseline | test | How is autism assessed in preschool children? | out of scope | - | 0.25 |
| keyword baseline | dev | How do solar panels produce electricity? | out of scope | - | 0.126 |
| keyword baseline | test | What causes migraine headaches in young adults? | out of scope | - | 0.23 |
| keyword baseline | dev | How can I improve my sleep during exams? | out of scope | - | 0.133 |
| keyword baseline | test | What are the stages of tooth decay? | out of scope | - | 0.188 |

