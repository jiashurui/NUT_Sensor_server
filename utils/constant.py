class Constant:
    class label_map:
        action_map = {
            '立つ': 0,
            'フラフラ': 1,
            'しゃがむ': 2,
            '跳ぶ': 3,
            '歩く': 4,
            '走る': 5
        }
        action_map_en = {
            'stand': 0,
            'Wandering': 1,
            'squat': 2,
            'jump': 3,
            'walk': 4,
            'run': 5
        }
        action_map_jp = {
            0: '立つ',
            1: 'フラフラ',
            2: 'しゃがむ',
            3: '跳ぶ',
            4: '歩く',
            5: '走る'
        }
        action_map_en_reverse = {
            0: 'stand',
            1: 'Wandering',
            2: 'squat',
            3: 'jump',
            4: 'walk',
            5: 'run'
        }

    class sub_label_split:
        direction_map = {
            'Turn_Left_45': 0,
            'Turn_Left_90': 1,
            'Turn_Left_135': 2,
            'Turn_Right_45': 3,
            'Turn_Right_90': 4,
            'Turn_Right_135': 5,
            'None': 6
        }

        direction_map_reverse = {
            0: 'Turn_Left_45',
            1: 'Turn_Left_90',
            2: 'Turn_Left_135',
            3: 'Turn_Right_45',
            4: 'Turn_Right_90',
            5: 'Turn_Right_135',
            6: 'None'
        }
        direction_map_jp = {
            0: '左に向く45度',
            1: '左に向く90度',
            2: '左に向く135度',
            3: '右に向く45度',
            4: '右に向く90度',
            5: '右に向く135度',
            6: 'None'
        }

        raise_hand_map = {
            'Raise_Left_Low': 0,
            'Raise_Left_Medium': 1,
            'Raise_Left_High': 2,
            'Raise_Right_Low': 3,
            'Raise_Right_Medium': 4,
            'Raise_Right_High': 5,
            'None': 6
        }

        raise_hand_map_reverse = {
            0: 'Raise_Left_Low',
            1: 'Raise_Left_Medium',
            2: 'Raise_Left_High',
            3: 'Raise_Right_Low',
            4: 'Raise_Right_Medium',
            5: 'Raise_Right_High',
            6: 'None'
        }

        raise_hand_map_jp = {
            0: '挙手（左/低）',
            1: '挙手（左/中）',
            2: '挙手（左/高）',
            3: '挙手（右/低）',
            4: '挙手（右/中）',
            5: '挙手（右/高）',
            6: 'None'
        }

    class sub_label_all:
        action_map = {
            'Turn_Left_45': 0,
            'Turn_Left_90': 1,
            'Turn_Left_135': 2,
            'Turn_Right_45': 3,
            'Turn_Right_90': 4,
            'Turn_Right_135': 5,
            'Raise_Left_Low': 6,
            'Raise_Left_Medium': 7,
            'Raise_Left_High': 8,
            'Raise_Right_Low': 9,
            'Raise_Right_Medium': 10,
            'Raise_Right_High': 11,
        }

        action_map_en_reverse = {
            0: 'Turn_Left_45',
            1: 'Turn_Left_90',
            2: 'Turn_Left_135',
            3: 'Turn_Right_45',
            4: 'Turn_Right_90',
            5: 'Turn_Right_135',
            6: 'Raise_Left_Low',
            7: 'Raise_Left_Medium',
            8: 'Raise_Left_High',
            9: 'Raise_Right_Low',
            10: 'Raise_Right_Medium',
            11: 'Raise_Right_High',
        }
