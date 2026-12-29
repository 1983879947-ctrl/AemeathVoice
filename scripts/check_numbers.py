import unittest

from mandarin_numbers import normalize_numbers


class NumberTests(unittest.TestCase):
    def test_counts(self):
        self.assertEqual(normalize_numbers("１２３４刚好够我们分"), "一二三四刚好够我们分")
        self.assertEqual(normalize_numbers("1 2 3 4"), "一 二 三 四")
        self.assertEqual(normalize_numbers("３、２、１"), "三、二、一")
        self.assertEqual(normalize_numbers("321开始"), "三二一开始")
        self.assertEqual(normalize_numbers("7234"), "七二三四")
        self.assertEqual(normalize_numbers("我数到3"), "我数到三")

    def test_times(self):
        self.assertEqual(normalize_numbers("12月30日"), "十二月三十日")
        self.assertEqual(normalize_numbers("4点20分"), "四点二十分")
        self.assertEqual(normalize_numbers("11:45"), "十一点四十五分")
        self.assertEqual(normalize_numbers("06:05"), "六点零五分")
        self.assertEqual(normalize_numbers("2026年"), "二零二六年")

    def test_other_words(self):
        self.assertEqual(normalize_numbers("7点半"), "七点半")
        self.assertEqual(normalize_numbers("一、二、三"), "一、二、三")
        self.assertEqual(normalize_numbers("1200"), "一千二百")
        self.assertEqual(normalize_numbers("101"), "一百零一")
        self.assertEqual(normalize_numbers("第10次"), "第十次")
        self.assertEqual(normalize_numbers("200米"), "二百米")
        self.assertEqual(normalize_numbers("005"), "零零五")


if __name__ == "__main__":
    unittest.main()
