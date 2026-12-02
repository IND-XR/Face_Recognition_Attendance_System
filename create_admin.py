from getpass import getpass
from werkzeug.security import generate_password_hash
from db_connection import (
    get_db_connection,
    check_user_login
)


def create_admin():

    print("\n===== CREATE ADMIN ACCOUNT =====\n")

    first_name = input("First name: ").strip()
    last_name = input("Last name: ").strip()
    email = input("Email address: ").strip().lower()

    password = getpass("Password: ")
    confirm_password = getpass("Confirm password: ")

    # Validate input
    if not all([first_name, last_name, email, password]):
        print("All fields are required.")
        return

    if len(password) < 12:
        print("Password must contain at least 12 characters.")
        return

    if password != confirm_password:
        print("Passwords do not match.")
        return

    # Hash password
    hashed_password = generate_password_hash(password)

    connection = get_db_connection()

    if connection is None:
        print("Database connection failed.")
        return

    try:
        with connection:
            with connection.cursor() as cursor:

                # Check existing admin
                cursor.execute("""
                    SELECT id
                    FROM tbladmin
                    WHERE emailaddress = %s
                """, (email,))

                if cursor.fetchone():
                    print("Admin email already exists.")
                    return

                # Create new admin
                cursor.execute("""
                    INSERT INTO tbladmin (
                        firstname,
                        lastname,
                        emailaddress,
                        password
                    )
                    VALUES (%s, %s, %s, %s)
                    RETURNING id
                """, (
                    first_name,
                    last_name,
                    email,
                    hashed_password
                ))

                admin_id = cursor.fetchone()[0]

        print("\nAdmin account created successfully!")
        print("Admin ID:", admin_id)
        print("Email:", email)

        # Test admin authentication
        user = check_user_login(
            email,
            password,
            "Admin"
        )

        if user:
            print("Admin authentication successful!")
        else:
            print("Admin authentication failed.")

    except Exception as e:
        print("Error creating admin:", e)


if __name__ == "__main__":
    create_admin()