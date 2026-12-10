from pydantic import BaseModel, EmailStr, Field
from typing import Optional

class Student(BaseModel):
    name: str
    age: Optional[int] = None  # age is optional and defaults to None if not provided
    email: Optional[EmailStr] = None  # email is optional and must be a valid email if provided #emailstr is a type provided by pydantic to validate email addresses
    cgpa: Optional[float] = Field(None, ge=0.0, le=4.0, description="CGPA must be between 0.0 and 4.0")  # cgpa is optional and must be between 0.0 and 4.0 if provided


new_student = {'name': 'John Doe', 'age': 20}
student = Student(**new_student)
print(student)
print(type(student))
student_dict = dict(student)
print(student_dict)

student_json = student.model_dump_json()
print(student_json)

new_student_invalid = {'name': 'Jane Doe', 'age': 'twenty'}
try:
    student_invalid = Student(**new_student_invalid)
except Exception as e:
    print(f"Error: {e}")

# default values
# class Student(BaseModel):
#     name: str = 'Ayush'
#     age: int
