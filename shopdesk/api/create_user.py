"""
Make people who may sign in to the API.

    python -m shopdesk.api.create_user --demo
        makes customers cust1, cust2, cust3 (customers 1, 2, 3) and staff 'anna', each with a RANDOM password printed once.
    python -m shopdesk.api.create_user --role customer --customer-id 2 --username cust2
    python -m shopdesk.api.create_user --role staff --username anna
        ask for the password (typing is hidden). Add --reset-password to change an existing user's password.
"""
import argparse
import getpass
import secrets
import sys

from shopdesk.api import store
from shopdesk.db import get_connection


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", help="the shop database file (default: data/shopdesk.db)")
    parser.add_argument("--demo", action="store_true", help="make three demo customers and one staff user with random passwords")
    parser.add_argument("--role", choices=("customer", "staff"))
    parser.add_argument("--username")
    parser.add_argument("--customer-id", type=int)
    parser.add_argument("--reset-password", action="store_true")
    args = parser.parse_args(argv)

    conn = get_connection(args.db)
    try:
        store.init_tables(conn)
        if args.demo:
            made = [("cust1", "customer", 1), ("cust2", "customer", 2), ("cust3", "customer", 3), ("anna", "staff", None)]
            print("Write these down now: the passwords are not stored and are shown only once.\n")
            for username, role, customer_id in made:
                if store.get_user(conn, username):
                    print(f"  {username:6} already exists (left as it is)")
                    continue
                password = secrets.token_urlsafe(12)
                store.create_user(conn, username, role, password, customer_id)
                print(f"  {username:6} {role:9} password: {password}")
            return 0
        if not (args.role and args.username):
            parser.error("give --role and --username (or use --demo)")
        password = getpass.getpass("Password (at least 10 characters): ")
        if password != getpass.getpass("Again: "):
            sys.exit("The two passwords differ. Nothing was changed.")
        store.create_user(conn, args.username, args.role, password, args.customer_id, replace=args.reset_password)
        print(f"Saved user '{args.username}' ({args.role}).")
        return 0
    except ValueError as exc:
        sys.exit(f"Not saved: {exc}")
    finally:
        conn.close()


if __name__ == "__main__":
    sys.exit(main())
