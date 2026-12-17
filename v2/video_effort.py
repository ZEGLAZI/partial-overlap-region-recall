"""Write the checked video policies in the standard comparison order."""
import csv
from table_rows import HERE, scores


if __name__ == '__main__':
    with (HERE/'results/effort.csv').open('w',encoding='utf8',newline='') as stream:
        csv.writer(stream).writerows(scores(videos=True)['effort'])
