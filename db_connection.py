import os
import psycopg

from psycopg import Error
from psycopg.rows import dict_row
from dotenv import load_dotenv
from werkzeug.security import (
    generate_password_hash,
    check_password_hash
)

load_dotenv()


# ==========================================
# DATABASE CONNECTION
# ==========================================

def get_db_connection():
    try:
        return psycopg.connect(
            host=os.getenv("DB_HOST"),
            port=int(os.getenv("DB_PORT", "5432")),
            dbname=os.getenv("DB_NAME"),
            user=os.getenv("DB_USER"),
            password=os.getenv("DB_PASSWORD"),
            sslmode=os.getenv("DB_SSLMODE", "require"),
            connect_timeout=30,
            options="-c timezone=Asia/Kolkata"
        )

    except Error as e:
        print(f"Database connection failed: {e}")
        return None


# ==========================================
# DATABASE HELPER FUNCTIONS
# ==========================================

COLUMN_NAMES = {
    "firstname": "firstName",
    "lastname": "lastName",
    "emailaddress": "emailAddress",
    "registrationnumber": "registrationNumber",
    "facultyname": "facultyName",
    "facultycode": "facultyCode",
    "facultyid": "facultyID",
    "coursecode": "courseCode",
    "courseid": "courseID",
    "unitcode": "unitCode",
    "lecturerid": "lecturerID",
    "datecreated": "dateCreated",
    "dateregistered": "dateRegistered",
    "phoneno": "phoneNo",
    "studentimage": "studentImage",
    "classname": "className",
    "currentstatus": "currentStatus",
    "classtype": "classType",
    "attendanceid": "attendanceID",
    "studentregistrationnumber": "studentRegistrationNumber",
    "attendancestatus": "attendanceStatus",
    "datemarked": "dateMarked",
    "venueid": "venueId",
    "regno": "regNo",
    "coursename": "courseName",
    "unitname": "unitName"
}


def normalize_row(row):
    if row is None:
        return None

    return {
        COLUMN_NAMES.get(key, key): value
        for key, value in row.items()
    }


def fetch_all(query, params=()):
    connection = get_db_connection()

    if connection is None:
        return []

    try:
        with connection:
            with connection.cursor(row_factory=dict_row) as cursor:
                cursor.execute(query, params)

                return [
                    normalize_row(row)
                    for row in cursor.fetchall()
                ]

    except Error as e:
        print(f"Database query error: {e}")
        return []


def fetch_one(query, params=()):
    connection = get_db_connection()

    if connection is None:
        return None

    try:
        with connection:
            with connection.cursor(row_factory=dict_row) as cursor:
                cursor.execute(query, params)
                return normalize_row(cursor.fetchone())

    except Error as e:
        print(f"Database query error: {e}")
        return None


def execute_query(query, params=()):
    connection = get_db_connection()

    if connection is None:
        return False

    try:
        with connection:
            with connection.cursor() as cursor:
                cursor.execute(query, params)

        return True

    except Error as e:
        print(f"Database execution error: {e}")
        return False


# ==========================================
# LOGIN
# ==========================================

def check_user_login(email, password, role):

    tables = {
        "Admin": "tbladmin",
        "Lecturer": "tbllecturer"
    }

    table = tables.get(role)

    if table is None:
        return None

    user = fetch_one(
        f"""
        SELECT *
        FROM {table}
        WHERE emailaddress = %s
        """,
        (email,)
    )

    if user and check_password_hash(
        user["password"], password
    ):
        user.pop("password", None)
        return user

    return None


# ==========================================
# DASHBOARD COUNTS
# ==========================================

def get_total_students():
    row = fetch_one(
        "SELECT COUNT(*) AS total FROM tblstudents"
    )
    return row["total"] if row else 0


def get_total_units():
    row = fetch_one(
        "SELECT COUNT(*) AS total FROM tblunit"
    )
    return row["total"] if row else 0


def get_total_lecturers():
    row = fetch_one(
        "SELECT COUNT(*) AS total FROM tbllecturer"
    )
    return row["total"] if row else 0


def get_total_faculties():
    row = fetch_one(
        "SELECT COUNT(*) AS total FROM tblfaculty"
    )
    return row["total"] if row else 0


# ==========================================
# FETCH LECTURERS
# ==========================================

def get_lecturers():
    return fetch_all("""
        SELECT id, firstname, lastname,
               emailaddress, phoneno,
               facultycode, coursecode, datecreated
        FROM tbllecturer
        ORDER BY firstname
    """)


# ==========================================
# FETCH STUDENTS
# ==========================================

def get_students():
    return fetch_all("""
        SELECT id,
               registrationnumber,
               firstname,
               lastname,
               faculty,
               coursecode,
               email,
               dateregistered
        FROM tblstudents
        ORDER BY registrationnumber
    """)


# ==========================================
# FETCH LECTURE ROOMS
# ==========================================

def get_lecture_rooms():
    return fetch_all("""
        SELECT *,
               classification AS classtype
        FROM tblvenue
        ORDER BY classname
    """)


# ==========================================
# FETCH COURSES
# ==========================================

def get_courses():
    return fetch_all("""
        SELECT
            c.id,
            c.name,
            c.coursecode,
            c.facultyid,

            (
                SELECT COUNT(*)
                FROM tblunit u
                WHERE u.courseid = c.coursecode
            ) AS total_units,

            (
                SELECT COUNT(*)
                FROM tblstudents s
                WHERE s.coursecode = c.coursecode
            ) AS total_students,

            TO_CHAR(
                c.datecreated, 'YYYY-MM-DD'
            ) AS datecreated

        FROM tblcourse c
        ORDER BY c.name
    """)


# ==========================================
# FETCH UNITS
# ==========================================

def get_units():
    return fetch_all("""
        SELECT
            u.id,
            u.name,
            u.unitcode AS code,
            u.courseid AS course,

            (
                SELECT COUNT(*)
                FROM tblstudents s
                WHERE s.coursecode = u.courseid
            ) AS total_students,

            u.datecreated AS date_created

        FROM tblunit u
        ORDER BY u.name
    """)


# ==========================================
# FETCH FACULTIES
# ==========================================

def get_faculties():
    return fetch_all("""
        SELECT id, facultyname, facultycode
        FROM tblfaculty
        ORDER BY facultyname
    """)


# ==========================================
# ADD FACULTY
# ==========================================

def add_faculty_to_db(faculty_code, faculty_name):
    return execute_query("""
        INSERT INTO tblfaculty (
            facultyname,
            facultycode,
            dateregistered
        )
        VALUES (%s, %s, CURRENT_DATE)
    """, (faculty_name, faculty_code))


# ==========================================
# ADD COURSE
# ==========================================

def add_course_to_db(name, code, faculty_id):

    faculty = fetch_one("""
        SELECT facultycode
        FROM tblfaculty
        WHERE facultycode = %s
    """, (faculty_id,))

    if not faculty:
        return False

    return execute_query("""
        INSERT INTO tblcourse (
            name,
            coursecode,
            facultyid,
            datecreated
        )
        VALUES (%s, %s, %s, CURRENT_DATE)
    """, (name, code, faculty_id))


# ==========================================
# ADD UNIT
# ==========================================

def add_unit_to_db(unit_code, unit_name, course_id):

    course = fetch_one("""
        SELECT coursecode
        FROM tblcourse
        WHERE coursecode = %s
    """, (course_id,))

    if not course:
        return False

    return execute_query("""
        INSERT INTO tblunit (
            unitcode,
            name,
            courseid,
            datecreated
        )
        VALUES (%s, %s, %s, CURRENT_DATE)
    """, (unit_code, unit_name, course_id))


# ==========================================
# LECTURER DETAILS
# ==========================================

def get_lecturer_by_email(email):

    lecturer = fetch_one("""
        SELECT
            l.id,
            l.firstname,
            l.lastname,
            l.emailaddress,
            l.phoneno,
            l.facultycode,
            l.coursecode,
            l.datecreated,

            (
                SELECT COUNT(*)
                FROM tblunit u
                WHERE u.lecturerid = l.id
            ) AS total_units

        FROM tbllecturer l
        WHERE l.emailaddress = %s
    """, (email,))

    if not lecturer:
        return None

    lecturer["courses"] = get_courses_by_faculty(
        lecturer["facultyCode"]
    )

    lecturer["units"] = fetch_all("""
        SELECT *
        FROM tblunit
        WHERE lecturerid = %s
    """, (lecturer["id"],))

    lecturer["venues"] = get_available_venues_by_course(
        lecturer["facultyCode"]
    )

    return lecturer


# ==========================================
# UNITS BY COURSE
# ==========================================

def get_units_by_course(course_id):
    return fetch_all("""
        SELECT
            u.id,
            u.name,
            u.unitcode,
            u.courseid
        FROM tblunit u
        JOIN tblcourse c
            ON u.courseid = c.coursecode
        WHERE c.id = %s
        ORDER BY u.name
    """, (course_id,))


# ==========================================
# STUDENTS BY COURSE AND UNIT
# ==========================================

def get_students_by_course_unit(course_id, unit_id):
    return fetch_all("""
        SELECT
            s.id,
            s.firstname,
            s.lastname,
            s.registrationnumber AS regno,
            s.email,
            s.coursecode,
            c.name AS coursename,
            u.name AS unitname

        FROM tblstudents s

        JOIN tblcourse c
            ON s.coursecode = c.coursecode

        JOIN tblunit u
            ON u.courseid = c.coursecode

        WHERE c.id = %s
          AND u.id = %s

        ORDER BY s.registrationnumber
    """, (course_id, unit_id))


# ==========================================
# LECTURER COURSES
# ==========================================

def get_lecturer_courses(lecturer_id):
    return fetch_all("""
        SELECT DISTINCT
            c.id,
            c.name,
            c.coursecode,
            c.facultyid

        FROM tblcourse c

        JOIN tblunit u
            ON u.courseid = c.coursecode

        WHERE u.lecturerid = %s
        ORDER BY c.name
    """, (lecturer_id,))


# ==========================================
# STUDENTS BY COURSE
# ==========================================

def get_students_by_course(course_id):
    return fetch_all("""
        SELECT
            s.id,
            s.firstname,
            s.lastname,
            s.registrationnumber AS regno,
            s.email,
            s.coursecode,
            c.name AS coursename

        FROM tblstudents s

        JOIN tblcourse c
            ON s.coursecode = c.coursecode

        WHERE c.id = %s
        ORDER BY s.registrationnumber
    """, (course_id,))


# ==========================================
# ADD VENUE
# ==========================================

def add_venue(
    className,
    currentStatus,
    capacity,
    classType,
    faculty_code
):

    faculty = fetch_one("""
        SELECT facultycode
        FROM tblfaculty
        WHERE facultycode = %s
    """, (faculty_code,))

    if not faculty:
        return False

    return execute_query("""
        INSERT INTO tblvenue (
            classname,
            currentstatus,
            capacity,
            classification,
            facultycode,
            datecreated
        )
        VALUES (
            %s, %s, %s, %s, %s, CURRENT_DATE
        )
    """, (
        className,
        currentStatus,
        capacity,
        classType,
        faculty_code
    ))


# ==========================================
# ADD LECTURER
# ==========================================

def add_lecturer_to_db(
    first_name,
    last_name,
    email,
    phone,
    password,
    faculty_id,
    course_code=None
):

    faculty = fetch_one("""
        SELECT facultycode
        FROM tblfaculty
        WHERE id = %s
    """, (faculty_id,))

    if not faculty or not course_code:
        print("Valid faculty and course are required")
        return False

    faculty_code = faculty["facultyCode"]

    course = fetch_one("""
        SELECT coursecode
        FROM tblcourse
        WHERE coursecode = %s
          AND facultyid = %s
    """, (course_code, faculty_code))

    if not course:
        return False

    hashed_password = generate_password_hash(password)

    return execute_query("""
        INSERT INTO tbllecturer (
            firstname,
            lastname,
            emailaddress,
            phoneno,
            password,
            facultycode,
            coursecode,
            datecreated
        )
        VALUES (
            %s, %s, %s, %s, %s, %s, %s,
            CURRENT_DATE::TEXT
        )
    """, (
        first_name,
        last_name,
        email,
        phone,
        hashed_password,
        faculty_code,
        course_code
    ))


# ==========================================
# COURSES BY FACULTY
# ==========================================

def get_courses_by_faculty(faculty_id):
    return fetch_all("""
        SELECT id, name, coursecode
        FROM tblcourse
        WHERE facultyid = %s
        ORDER BY name
    """, (faculty_id,))


# ==========================================
# ADD STUDENT
# ==========================================

def add_student_to_db(
    first_name,
    last_name,
    email,
    reg_no,
    course_id,
    faculty
):

    return execute_query("""
        INSERT INTO tblstudents (
            firstname,
            lastname,
            email,
            registrationnumber,
            coursecode,
            faculty,
            dateregistered
        )
        VALUES (
            %s, %s, %s, %s, %s, %s,
            CURRENT_DATE::TEXT
        )
    """, (
        first_name,
        last_name,
        email,
        reg_no,
        course_id,
        faculty
    ))


# ==========================================
# COURSE TOTALS
# ==========================================

def update_course_totals(course_id):

    # Totals are calculated dynamically.
    # No database UPDATE is required.

    return True


# ==========================================
# FACULTY TOTALS
# ==========================================

def update_faculty_totals(faculty_id):

    # Totals are calculated dynamically.
    # No database UPDATE is required.

    return True


# ==========================================
# VENUES BY COURSE
# ==========================================

def get_venues_by_course(course_id):
    return fetch_all("""
        SELECT
            v.*,
            v.classification AS classtype

        FROM tblvenue v

        JOIN tblcourse c
            ON v.facultycode = c.facultyid

        WHERE c.id = %s
        ORDER BY v.classname
    """, (course_id,))


# ==========================================
# AVAILABLE VENUES
# ==========================================

def get_available_venues_by_course(faculty_code):
    return fetch_all("""
        SELECT
            id,
            classname,
            currentstatus,
            capacity,
            classification AS classtype

        FROM tblvenue

        WHERE facultycode = %s
          AND LOWER(currentstatus) = 'available'

        ORDER BY classname
    """, (faculty_code,))


# ==========================================
# STUDENTS FOR ATTENDANCE
# ==========================================

def get_students_for_course_unit(course_id, unit_id):
    return fetch_all("""
        SELECT
            s.registrationnumber,

            CONCAT(
                s.firstname, ' ', s.lastname
            ) AS name

        FROM tblstudents s

        JOIN tblcourse c
            ON s.coursecode = c.coursecode

        JOIN tblunit u
            ON u.courseid = c.coursecode

        WHERE c.id = %s
          AND u.id = %s

        ORDER BY s.registrationnumber
    """, (course_id, unit_id))


# ==========================================
# ATTENDANCE RECORDS
# ==========================================

def get_attendance_for_unit(unit_id):
    return fetch_all("""
        SELECT
            studentregistrationnumber
                AS registrationnumber,

            attendancestatus,
            datemarked

        FROM tblattendance

        WHERE unit = (
            SELECT unitcode
            FROM tblunit
            WHERE id = %s
        )

        ORDER BY datemarked
    """, (unit_id,))