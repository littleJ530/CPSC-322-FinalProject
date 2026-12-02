import Classifiers.myUtils

import copy
import csv
import statistics
#from tabulate import tabulate

class MyPyTable:

    def __init__(self, column_names=None, data=None):
        if column_names is None:
            column_names = []
        self.column_names = copy.deepcopy(column_names)
        if data is None:
            data = []
        self.data = copy.deepcopy(data)

    #def pretty_print(self):
    #    """Prints the table in a nicely formatted grid structure."""
    #    print(tabulate(self.data, headers=self.column_names))

    def get_shape(self):
        num_columns = len(self.column_names)
        num_rows = len(self.data)
        return num_rows, num_columns

    def get_column(self, col_identifier, include_missing_values=True):
        if isinstance(col_identifier, str):
            if col_identifier not in self.column_names:
                raise ValueError("Column name not found")
            col_index = self.column_names.index(col_identifier)

        elif isinstance(col_identifier, int):
            if col_identifier < 0 or col_identifier >= len(self.column_names):
                raise ValueError("Column index out of range")
            col_index = col_identifier

        else:
            raise ValueError("Invalid column identifier")

        column = []
        for row in self.data:
            value = row[col_index]
            if include_missing_values or value != "NA":
                column.append(value)

        return column

    def convert_to_numeric(self):
        for row in self.data:
            for i in range(len(row)):
                try:
                    row[i] = float(row[i])
                except (ValueError, TypeError):
                    pass

    def drop_rows(self, row_indexes_to_drop):
        for i in sorted(row_indexes_to_drop, reverse=True):
            self.data.pop(i)
        pass

    def load_from_file(self, filename):
        with open(filename, "r", newline="", encoding="utf-8-sig") as infile:
            reader = csv.reader(infile)
            rows = list(reader)

        if not rows:
            self.column_names = []
            self.data = []
            return self

        self.column_names = rows[0]
        self.data = [row for row in rows[1:]]

        self.convert_to_numeric()
        return self

    def save_to_file(self, filename):
        with open(filename, "w", newline="") as outfile:
            writer = csv.writer(outfile)
            writer.writerow(self.column_names)

            for row in self.data:
                writer.writerow(row)

    def find_duplicates(self, key_column_names):
        key_indexes = []
        for name in key_column_names:
            if name not in self.column_names:
                raise ValueError("Column name not found")
            key_indexes.append(self.column_names.index(name))

        seen = set()
        duplicates = []

        for i, row in enumerate(self.data):
            key = tuple(row[index] for index in key_indexes)

            if key in seen:
                duplicates.append(i)
            else:
                seen.add(key)

        return duplicates

    def remove_rows(self, indexes):
        new_data = []

        for i in range(len(self.data)):
            if i not in indexes:
                new_data.append(self.data[i])

        self.data = new_data


    
    def remove_rows_with_missing_values(self):
        new_data = []

        for row in self.data:
            if "NA" not in row:
                new_data.append(row)

        self.data = new_data

    def replace_missing_values_with_column_average(self, col_name):
        if col_name not in self.column_names:
            raise ValueError("Column name not found")        

        col_index = self.column_names.index(col_name)

        values = []
        for row in self.data:
            value = row[col_index]
            if value != "NA" and isinstance(value, (int, float)):
                values.append(value)

        if not values:
            return

        average = sum(values) / len(values)

        for row in self.data:
            if row[col_index] == "NA":
                row[col_index] = average
   

    def compute_summary_statistics(self, col_names):
        summary_columns = ["attribute", "min", "max", "mid", "avg", "median"]
        summary_data = []

        for col_name in col_names:
            values = self.get_column(col_name, include_missing_values=False)

            numeric_values = []

            for value in values:
                if isinstance(value, (int, float)):
                    numeric_values.append(value)

            if len(numeric_values) == 0:
                continue

            minimum = min(numeric_values)
            maximum = max(numeric_values)
            mid = (minimum + maximum) / 2
            average = sum(numeric_values) / len(numeric_values)

            sorted_values = sorted(numeric_values)
            n = len(sorted_values)
            middle = n // 2

            if n % 2 == 0:
                median = (sorted_values[middle - 1] + sorted_values[middle]) / 2
            else:
                median = sorted_values[middle]

            summary_data.append([col_name, minimum, maximum, mid, average, median])

        return MyPyTable(summary_columns, summary_data)

    def perform_inner_join(self, other_table, key_column_names):
        new_columns = self.column_names.copy()

        for name in other_table.column_names:
            if name not in key_column_names:
                new_columns.append(name)

        joined_data = []

        for left_row in self.data:
            for right_row in other_table.data:

                match = True

                for name in key_column_names:
                    left_index = self.column_names.index(name)
                    right_index = other_table.column_names.index(name)

                    if left_row[left_index] != right_row[right_index]:
                        match = False
                        break

                if match:
                    new_row = left_row.copy()

                    for i, name in enumerate(other_table.column_names):
                        if name not in key_column_names:
                            new_row.append(right_row[i])

                    joined_data.append(new_row)

        return MyPyTable(new_columns, joined_data)

    def perform_full_outer_join(self, other_table, key_column_names):
        for name in key_column_names:
            if name not in self.column_names:
                raise ValueError("Key column missing from first table")
            if name not in other_table.column_names:
                raise ValueError("Key column missing from second table")

        new_columns = self.column_names.copy()
        for name in other_table.column_names:
            if name not in key_column_names:
                new_columns.append(name)

        left_key_indexes = [
            self.column_names.index(name) for name in key_column_names
        ]
        right_key_indexes = [
            other_table.column_names.index(name)
            for name in key_column_names
        ]

        right_nonkey_indexes = [
            i for i, name in enumerate(other_table.column_names)
            if name not in key_column_names
        ]

        joined_data = []
        matched_right_rows = set()

        # Add matches and unmatched rows from the left table.
        for left_row in self.data:
            left_key = tuple(
                left_row[i] for i in left_key_indexes
            )

            matches = []
            for j, right_row in enumerate(other_table.data):
                right_key = tuple(
                    right_row[i] for i in right_key_indexes
                )

                if left_key == right_key:
                    matches.append((j, right_row))

            if matches:
                for j, right_row in matches:
                    new_row = left_row.copy()
                    for i in right_nonkey_indexes:
                        new_row.append(right_row[i])
                    joined_data.append(new_row)
                    matched_right_rows.add(j)
            else:
                new_row = left_row.copy()
                new_row.extend(["NA"] * len(right_nonkey_indexes))
                joined_data.append(new_row)

        # Add right-side rows that had no matching left row.
        for j, right_row in enumerate(other_table.data):
            if j not in matched_right_rows:
                new_row = ["NA"] * len(self.column_names)

                # Fill the shared key columns using the right-side values.
                for key_name, right_index in zip(
                    key_column_names, right_key_indexes
                ):
                    left_index = self.column_names.index(key_name)
                    new_row[left_index] = right_row[right_index]

                # Fill any other columns from the right table.
                for i in right_nonkey_indexes:
                    new_row.append(right_row[i])

                joined_data.append(new_row)

        return MyPyTable(new_columns, joined_data)