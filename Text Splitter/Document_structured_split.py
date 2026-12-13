from langchain_text_splitters import RecursiveCharacterTextSplitter

text = """
class Book:
    def __init__(self, book_id, title, author, total_copies):
        self.book_id = book_id
        self.title = title
        self.author = author
        self.total_copies = total_copies
        self.available_copies = total_copies
        self.borrowed_by = []

    def display_details(self):
        print(f"Book ID: {self.book_id}")
        print(f"Title: {self.title}")
        print(f"Author: {self.author}")
        print(f"Total Copies: {self.total_copies}")
        print(f"Available Copies: {self.available_copies}")

    def is_available(self):
        return self.available_copies > 0

    def borrow_book(self, student_name):
        if self.is_available():
            self.available_copies -= 1
            self.borrowed_by.append(student_name)
            print(f"{self.title} has been borrowed by {student_name}.")
            return True
        else:
            print(f"Sorry! {self.title} is currently unavailable.")
            return False

    def return_book(self, student_name):
        if student_name in self.borrowed_by:
            self.borrowed_by.remove(student_name)
            self.available_copies += 1
            print(f"{student_name} returned {self.title}.")
            return True
        else:
            print(f"{student_name} has not borrowed this book.")
            return False

    def get_borrowing_history(self):
        if not self.borrowed_by:
            print("No one has borrowed this book yet.")
        else:
            print("Currently borrowed by:")
            for student in self.borrowed_by:
                print(student)


class Library:
    def __init__(self, library_name):
        self.library_name = library_name
        self.books = []
        self.members = []

    def add_book(self, book):
        self.books.append(book)
        print(f"{book.title} added to {self.library_name}.")

    def register_member(self, student_name):
        if student_name not in self.members:
            self.members.append(student_name)
            print(f"{student_name} registered successfully.")
        else:
            print(f"{student_name} is already registered.")

    def find_book(self, title):
        for book in self.books:
            if book.title.lower() == title.lower():
                return book
        return None

    def issue_book(self, title, student_name):
        if student_name not in self.members:
            print("Please register before borrowing books.")
            return

        book = self.find_book(title)

        if book is None:
            print(f"Book '{title}' not found.")
            return

        book.borrow_book(student_name)

    def accept_return(self, title, student_name):
        book = self.find_book(title)

        if book is None:
            print("Book not found.")
            return

        book.return_book(student_name)

    def display_all_books(self):
        if not self.books:
            print("The library has no books.")
            return

        print(f"\nBooks available in {self.library_name}:")
        for book in self.books:
            print("--------------------------")
            book.display_details()

    def search_books_by_author(self, author_name):
        found_books = []

        for book in self.books:
            if book.author.lower() == author_name.lower():
                found_books.append(book)

        if found_books:
            print(f"Books written by {author_name}:")
            for book in found_books:
                print(book.title)
        else:
            print(f"No books found by {author_name}.")

    def calculate_total_books(self):
        total = 0

        for book in self.books:
            total += book.total_copies

        return total


# Creating a library object
my_library = Library("Central City Library")

# Creating book objects
book1 = Book(101, "Python Programming", "John Smith", 5)
book2 = Book(102, "Data Structures", "Robert Martin", 3)
book3 = Book(103, "Machine Learning Basics", "Andrew Ng", 4)

# Adding books to the library
my_library.add_book(book1)
my_library.add_book(book2)
my_library.add_book(book3)

# Registering library members
my_library.register_member("Ayush")
my_library.register_member("Rahul")
my_library.register_member("Priya")

# Display all books
my_library.display_all_books()

# Borrowing books
my_library.issue_book("Python Programming", "Ayush")
my_library.issue_book("Data Structures", "Rahul")
my_library.issue_book("Python Programming", "Priya")

# Searching for books
my_library.search_books_by_author("John Smith")

# Returning a book
my_library.accept_return("Python Programming", "Ayush")

# Display borrowing history
book1.get_borrowing_history()

# Calculate total books
total = my_library.calculate_total_books()
print(f"Total copies in library: {total}")
"""

splitter = RecursiveCharacterTextSplitter.from_language(
    language="python",
    chunk_size=400,
    chunk_overlap=0,
)

chunks = splitter.split_text(text)
print(len(chunks))
print(chunks[0])