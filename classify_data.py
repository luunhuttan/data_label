import json
import re
import unicodedata
from pathlib import Path
import pandas as pd

# ========= Text normalize & keyword matching =========
def strip_accents(s: str) -> str:
    s = unicodedata.normalize("NFD", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return unicodedata.normalize("NFC", s)

def normalize_text(s: str) -> str:
    s = s.lower().strip()
    s = strip_accents(s)
    # chuẩn hoá khoảng trắng + ký tự
    s = re.sub(r"[\t\r\n]+", " ", s)
    s = re.sub(r"[""\"'`']", "", s)
    s = re.sub(r"[^\w\s\-\+\#@:/]", " ", s)  # giữ ký tự hay dùng trong chat
    s = re.sub(r"\s+", " ", s).strip()
    return s

def is_short_token(kw: str) -> bool:
    # token ngắn dễ gây match sai -> dùng word-boundary
    return (" " not in kw) and (len(kw) <= 4)

def keyword_in_text(text_norm: str, kw_norm: str) -> bool:
    if not kw_norm:
        return False
    if " " in kw_norm:
        return kw_norm in text_norm
    if is_short_token(kw_norm):
        # match nguyên từ (tránh: "hi" match trong "thit")
        pattern = r"(?<!\w)" + re.escape(kw_norm) + r"(?!\w)"
        return re.search(pattern, text_norm) is not None
    return kw_norm in text_norm

def preprocess_keywords(d: dict) -> dict:
    out = {}
    for label, kws in d.items():
        norm_list = []
        for kw in kws:
            # emoji: giữ nguyên; từ khoá chữ: normalize bỏ dấu
            if any(ch in kw for ch in ["😊", "😍", "❤", "👍", "🥰", "😡", "😤", "👎", "💢", "😞", "😠", "🤬", "😭", "😢", "🙏"]):
                norm_list.append(kw)
            else:
                norm_list.append(normalize_text(kw))
        # loại trùng
        out[label] = sorted(set([k for k in norm_list if k]))
    return out

# ========= Keywords cho Intent (mở rộng + sai chính tả) =========
# ========= Keywords cho Intent (mở rộng + sai chính tả) =========
INTENT_KEYWORDS = {
    "chao_hoi_chung": [
        # chào hỏi
        "xin chào", "chào", "hello", "hi", "alo", "chào shop", "chào bạn", "chao shop", "chao ban",
        "good morning", "good evening", "good night", "hê lô", "hế lô", "helo", "hallo",
        "a lô", "alô", "a lo", "allo", "chao nha", "chào nhaa", "chaò", "chào bạn nhé",
        "hi shop", "hi bạn", "hi ban", "chào ad", "chao ad", "shop ơi", "shop oi",
        # cảm ơn
        "cảm ơn", "cám ơn", "thanks", "thank", "thank you", "cam on", "camon", "cam ơn",
        "cảm ơn shop", "cam on shop", "tks", "thks", "thankiu", "thanku", "thenks", "iu shop", "yeu shop",
        # tạm biệt
        "tạm biệt", "bye", "goodbye", "hẹn gặp", "chào nhé", "chao nhe", "bye bye", "bai bai",
        "bái bai", "gặp lại", "gap lai", "hen gap", "hẹn gặp lại", "see you", "seeyou", "pp"
    ],
    "dat_ban": [
        "đặt bàn", "dat ban", "book bàn", "book ban", "booking", "giữ bàn", "giu ban",
        "đặt chỗ", "dat cho", "giữ chỗ", "giu cho", "reserve", "reservation",
        "đặt trước", "dat truoc", "giữ trước", "giu truoc", "lấy bàn", "lay ban",
        # ngữ cảnh bàn theo số người / thời gian
        "bàn 2", "ban 2", "bàn 4", "ban 4", "bàn 6", "ban 6", "bàn 8", "ban 8", "bàn 10", "ban 10",
        "mấy người", "may nguoi", "mấy khách", "may khach", "người lớn", "nguoi lon",
        "tối nay", "toi nay", "trưa nay", "trua nay", "sáng mai", "sang mai", "chiều nay", "chieu nay",
        "đặt bàn cho", "dat ban cho", "book cho", "giữ cho", "giu cho",
        "còn bàn", "con ban", "hết bàn", "het ban", "full bàn", "full ban",
        # sai chính tả
        "đăt bàn", "dăt ban", "dặt bàn", "đạt bàn", "boook", "boook ban", "datban"
    ],
    "dat_mon_an": [
        "đặt món", "dat mon", "gọi món", "goi mon", "order", "oder", "oda", "ooder",
        "mua", "lấy", "lay", "mang về", "mang ve", "take away", "takeaway", "tek away",
        "gói", "goi", "cho mình", "cho toi", "cho tôi", "cho em", "cho anh", "cho chị", "cho chi",
        "cho xin", "gui minh", "gửi mình", "ship cho", "giao cho", "gửi cho", "gui cho",
        "lên món", "len mon", "dọn món", "don mon", "bưng ra", "bung ra",
        # số lượng / combo
        "1 phần", "2 phần", "3 phần", "4 phần", "5 phần", "mot phan", "hai phan", "ba phan",
        "1 suất", "2 suất", "3 suất", "4 suất", "5 suất",
        "combo", "set", "suất", "suat", "xuất", "xuat", "mẹt", "met",
        # sai chính tả
        "đăt món", "dăt mon", "goi mon", "gọi mớn", "oderr", "odder", "ordeer",
        "cho minh", "cho mìn", "cho mih", "cho tôj", "cho toj", "mua mon", "mua món"
    ],
    "yeu_cau_mon_an": [
        "thêm", "them", "bớt", "bot", "không lấy", "khong lay", "bỏ", "bo",
        "ít", "it", "nhiều", "nhieu", "nhiều hơn", "nhieu hon", "ít hơn", "it hon",
        "không hành", "khong hanh", "không ớt", "khong ot", "ít cay", "it cay", "nhiều cay", "nhieu cay",
        "không đường", "khong duong", "ít đường", "it duong", "thêm đường", "them duong",
        "không rau", "khong rau", "thêm rau", "them rau", "ít rau", "it rau",
        "đổi", "doi", "thay", "thay thế", "thay the", "tách", "tach", "để riêng", "de rieng",
        "không đá", "khong da", "ít đá", "it da", "nhiều đá", "nhieu da",
        "nóng", "nong", "lạnh", "lanh", "ấm", "am", "nguội", "nguoi",
        "chín", "chin", "tái", "tai", "vừa", "vua",
        # thêm topping / size
        "thêm trứng", "them trung", "thêm thịt", "them thit", "thêm rau", "them rau", "thêm sốt", "them sot",
        "size lớn", "size lon", "size nhỏ", "size nho", "size vừa", "size vua",
        "upsize", "up size", "up sai", "upsai", "size l", "size m", "size s",
        # sai chính tả
        "thêmm", "bottt", "không hàn", "không hanh", "ít cayyy", "nhiu cay", "nhìu cay",
        "ko đường", "ko duong", "ko da", "k đá", "k da", "hem đá", "hem da"
    ],
    "phan_hoi_tich_cuc": [
        "ngon", "ngon quá", "ngon qua", "tuyệt", "tuyet", "tuyệt vời", "tuyet voi",
        "thích", "thich", "hay", "tốt", "tot", "xuất sắc", "xuat sac",
        "hài lòng", "hai long", "ok", "ổn", "on", "đỉnh", "dinh", "đỉnh cao", "dinh cao",
        "xịn", "xin", "xịn xò", "xin xo", "chuẩn", "chuan", "chuẩn vị", "chuan vi",
        "đúng ý", "dung y", "ưng", "ung", "ưng quá", "ung qua", "ưng ý", "ung y",
        "perfect", "amazing", "great", "love", "yêu", "yeu", "lovely", "nice", "nai",
        "best", "number one", "no1", "số 1", "so 1", "5 sao", "5 star", "10 điểm", "10 diem",
        "đẹp", "dep", "xinh", "sang", "chất", "chat", "mlem", "yummy",
        "thân thiện", "than thien", "nhiệt tình", "nhiet tinh", "chu đáo", "chu dao",
        "nhanh", "lẹ", "giao nhanh", "ship nhanh", "đóng gói kỹ", "dong goi ky",
        "đáng tiền", "dang tien", "rẻ", "re", "hợp lý", "hop ly",
        # sai chính tả
        "ngonnnn", "ngon wa", "ngon wá", "ngonnn", "tuyet voiii", "tuyêt voi",
        "thik", "thík", "thíck", "thich qua", "hay qua", "hay quá",
        "okee", "okie", "oki", "okela", "okê", "oke", "ngon lắm", "ngon lam",
        "đep", "đepj", "xinhh", "xinh xỉu", "xinh xiu", "iu", "yeuu"
    ],
    "phan_hoi_tieu_cuc": [
        "dở", "tệ", "tệ quá",
        "chậm", "cham", "lâu quá", "lau qua", "chậm quá", "cham qua",
        "thất vọng", "that vong", "thất vọng quá", "that vong qua",
        "khiếu nại", "khieu nai", "phàn nàn", "phan nan", "feedback", "góp ý", "gop y",
        "không ngon", "khong ngon", "mặn quá", "man qua", "nhạt", "nhat", "nhạt quá", "nhat qua",
        "không ok", "khong ok", "không ổn", "khong on", "không được", "khong duoc",
        "đắt", "dat", "mắc", "mac", "giá cao", "gia cao", "chém", "chem",
        "thái độ", "thai do", "bất lịch sự", "bat lich su", "vô duyên", "vo duyen",
        "dơ", "bẩn", "có tóc", "co toc", "có sâu", "co sau", "mất vệ sinh", "mat ve sinh",
        # lỗi đơn hàng
        "thiếu món", "thieu mon", "giao sai", "giao nhầm", "giao nham",
        "nhầm món", "nham mon", "sai món", "sai mon", "lộn món", "lon mon",
        "đổ", "vỡ", "bể", "hư", "hỏng", "nát",
        "không thấy", "khong thay", "chưa nhận", "chua nhan", "chưa giao", "chua giao",
        "móp", "méo", "rách", "rach", "xấu", "xau", "cũ", "cu", "ố", "o",
        # thái độ
        "tức", "giận", "gian", "bực", "bực mình", "buc minh", "khó chịu", "kho chiu",
        "không hài lòng", "khong hai long", "k hài lòng", "k hai long", "ko hài lòng", "ko hai long", 
        "chả hài lòng", "cha hai long", "không thích", "khong thich", "k thích", "k thich", "ko thích", "ko thich", "ghét", "ghet",
        "hở keo", "ho keo", "bung keo", "xuoc", "xước", "trầy", "tray",
        # sai chính tả
        "dởm", "tệ quá", "te qua", "teeee", "channn", "cham wa", "chậm wá",
        "ko ngon", "k ngon", "hem ngon", "hk ngon", "loi roi", "lỗi rồi",
        "lua dao", "lừa đảo", "treo đầu dê", "treo dau de"
    ],
    "thong_tin_quan": [
        "mấy giờ", "may gio", "giờ mở", "gio mo", "giờ đóng", "gio dong",
        "đóng cửa", "dong cua", "mở cửa", "mo cua", "giờ hoạt động", "gio hoat dong",
        "địa chỉ", "dia chi", "ở đâu", "o dau", "chỗ nào", "cho nao", "quán ở", "quan o",
        "địa điểm", "dia diem", "vị trí", "vi tri", "location", "locasion",
        "gửi xe", "gui xe", "đỗ xe", "do xe", "parking", "bãi xe", "bai xe", "để xe", "de xe",
        "không gian", "khong gian", "chỗ ngồi", "cho ngoi", "tại quán", "tai quan",
        "chi nhánh", "chi nhanh", "cơ sở", "co so", "hệ thống", "he thong",
        "đường nào", "duong nao", "quận mấy", "quan may", "gần đây", "gan day",
        # tiện ích thường hỏi
        "wifi", "pass wifi", "password wifi", "mật khẩu wifi", "mat khau wifi",
        "phòng riêng", "phong rieng", "phòng vip", "phong vip", "vip room",
        "máy lạnh", "may lanh", "điều hoà", "dieu hoa", "điều hòa", "dieu hoa",
        "pet", "thú cưng", "thu cung", "cho chó", "cho cho", "mang thú", "mang thu",
        "trẻ em", "tre em", "em bé", "em be", "ghế trẻ em", "ghe tre em", "baby",
        "hút thuốc", "hut thuoc", "smoking",
        # sai chính tả
        "địa chỉ", "đia chỉ", "dia chi", "ở dâu", "o dau", "cho nao", "chổ nào",
        "máy lanh", "may lạnh", "dieu hoa", "điêu hòa", "wifii", "wifi pass"
    ],
    "thong_tin_dich_vu": [
        "ship", "giao hàng", "giao hang", "delivery", "freeship", "free ship",
        "phí ship", "phi ship", "phí giao", "phi giao", "phí vận chuyển", "phi van chuyen",
        "ship qua", "giao toi", "giao tới", "giao den", "giao đến", "ship đến", "ship den",
        "bao lâu", "bao lau", "mấy phút", "may phut", "bao giờ có", "bao gio co",
        # app giao hàng
        "grab", "grabfood", "grab food", "shopeefood", "shopee food", "now", "befood", "be food",
        "gojek", "loship", "lo ship", "baemin", "beamin",
        # dịch vụ tiệc
        "set up tiệc", "set up tiec", "tổ chức tiệc", "to chuc tiec", "đặt tiệc", "dat tiec",
        "tiệc sinh nhật", "tiec sinh nhat", "tiệc công ty", "tiec cong ty", "tất niên", "tat nien",
        "trang trí", "trang tri", "decor",
        "phục vụ", "phuc vu", "hotline", "liên hệ", "lien he", "số điện thoại", "so dien thoai",
        "contact", "sdt", "số đt", "so dt", "alo",
        # sai chính tả
        "ship hang", "shíp", "shiip", "giao hang", "giao hàn", "freee ship", "free shipp",
        "graab", "grabb", "shopee foood", "deliveryy"
    ],
    "thong_tin_phuong_thuc_thanh_toan": [
        "thanh toán", "thanh toan", "trả tiền", "tra tien", "payment", "pay",
        "momo", "mo mo", "zalopay", "zalo pay", "zalo", "chuyển khoản", "chuyen khoan", "ck",
        "tiền mặt", "tien mat", "cash", "thẻ", "the", "visa", "mastercard", "jcb",
        "pos", "quẹt thẻ", "quet the", "quét thẻ", "cà thẻ", "ca the",
        "apple pay", "google pay", "samsung pay", "vnpay", "vn pay", "banking", "bank",
        "internet banking", "mobile banking", "qr code", "qr", "scan qr", "mã qr", "ma qr",
        "xuất hóa đơn", "xuat hoa don", "hóa đơn", "hoa don", "vat", "đỏ", "hóa đơn đỏ",
        "số tài khoản", "so tai khoan", "stk",
        # sai chính tả
        "thanh tóan", "thanh toann", "momoo", "zaloopay", "chuyên khoản", "chuyen khoan",
        "tien măt", "tiền mạt", "visaa", "mastercarrd", "vnpaay"
    ],
    "thong_tin_mon_an": [
        # Giá cả / menu
        "giá", "gia", "bao nhiêu", "bao nhieu", "bn", "tiền", "tien", "bnh", "bnhiu", "bao nhiu",
        "menu", "thực đơn", "thuc don", "bảng giá", "bang gia", "price", "pricee",
        "khuyến mãi", "khuyen mai", "km", "ưu đãi", "uu dai", "giảm giá", "giam gia",
        "voucher", "coupon", "mã giảm", "ma giam", "code", "promo", "deal",
        # Thành phần / dị ứng / chay
        "thành phần", "thanh phan", "nguyên liệu", "nguyen lieu", "có gì", "co gi", "gồm gì", "gom gi",
        "trong đó", "trong do", "bên trong", "ben trong", "làm từ", "lam tu",
        "dị ứng", "di ung", "allergy", "chay", "ăn chay", "an chay", "thuần chay", "thuan chay",
        "healthy", "eat clean", "ít dầu", "it dau", "ít mỡ", "it mo", "low carb", "keto",
        # Hương vị / mức độ
        "cay", "mặn", "man", "ngọt", "ngot", "béo", "beo", "chua", "tanh", "đắng", "dang",
        "hương vị", "huong vi", "vị gì", "vi gi", "mùi vị", "mui vi", "taste",
        "giòn", "gion", "mềm", "mem", "dai", "xốp", "xop", "tan", "chảy", "chay", "đậm đà", "dam da",
        # Khẩu phần / size / thời gian
        "khẩu phần", "khau phan", "size", "sai", "phần", "phan", "suất", "suat",
        "cho mấy người", "cho may nguoi", "đủ mấy người", "du may nguoi", "ăn mấy người", "an may nguoi",
        "bao lâu", "bao lau", "mất bao lâu", "mat bao lau", "thời gian", "thoi gian", "làm bao lâu", "lam bao lau",
        "bảo quản", "bao quan", "để được", "de duoc", "giữ được", "giu duoc", "hạn sử dụng", "han su dung", "hsd",
        # Đặc điểm món
        "nóng", "nong", "lạnh", "lanh", "tươi", "tuoi", "đông lạnh", "dong lanh",
        "best seller", "bestseller", "bán chạy", "ban chay", "hot", "nổi bật", "noi bat",
        "món mới", "mon moi", "new", "recommend", "gợi ý", "goi y", "đề xuất", "de xuat", "signature",
        # Câu hỏi chung
        "có không", "co khong", "ko", "không", "khong", "k", "hem", "hk", "hông",
        "có bán", "co ban", "bán", "ban", "còn", "con", "hết", "het", "còn hàng", "con hang", "hết hàng", "het hang",
        "là gì", "la gi", "như thế", "nhu the", "thế nào", "the nao", "sao", "như nào", "nhu nao",
        "món gì", "mon gi", "cái gì", "cai gi", "đồ gì", "do gi",
        # sai chính tả
        "gia", "giá", "bao nhiu", "bao nhỉu", "bao nhìu", "tien", "tiền", "bn tien", "bn tiền",
        "menuuu", "menuu", "thanh phan", "thành phàn", "nguyen lieu", "nguyên liêu",
        "vi gi", "vị gỉ", "vi j", "vị j", "vi gì", "hương vi", "huong vị"
    ],
}

# ========= Keywords cho Emotion (mở rộng + sai chính tả) =========
EMOTION_KEYWORDS = {
    "tich_cuc": [
        "ngon", "ngon qua", "ngon quá", "tuyet", "tuyệt", "tuyet voi", "tuyệt vời",
        "thich", "thích", "hai long", "hài lòng", "ok", "oke", "okee", "okie",
        "on", "ổn", "dinh", "đỉnh", "xuat sac", "xuất sắc",
        "xin", "xịn", "xin xo", "xịn xò", "chuan", "chuẩn",
        "perfect", "amazing", "great", "love", "yeu", "yêu", "lovely", "nice",
        "cam on", "cảm ơn", "thanks", "thank", "thank you", "tks", "thks",
        "best", "number one", "no1", "5 sao", "5 star", "10 điểm", "10 diem",
        "đẹp", "dep", "xinh", "sang", "chất", "chat", "mlem", "yummy",
        "thân thiện", "than thien", "nhiệt tình", "nhiet tinh", "chu đáo", "chu dao",
        "nhanh", "lẹ", "giao nhanh", "ship nhanh", "đóng gói kỹ", "dong goi ky",
        "đáng tiền", "dang tien", "rẻ", "re", "hợp lý", "hop ly", "ưng", "ung",
        # emoji
        "🙏", "😊", "😍", "❤", "👍", "🥰", "💖", "💕", "🤩", "😁", "😄", "😘", "😚", "🤗", "💐", "🌹", "👌", "🫶",
        # sai chính tả
        "ngonnnn", "ngon wa", "ngon wá", "tuyet voiii", "thik", "thík",
        "okela", "okê", "ngon lắm", "ngon lam", "hay qua", "hay quá",
        "đep", "đepj", "xinhh", "xinh xỉu", "xinh xiu", "iu", "yeuu"
    ],
    "tieu_cuc": [
        "do", "dở", "dởm", "te", "tệ", "chan", "chán", "nguoi", "nguội",
        "cham", "chậm", "lau", "lâu", "sai", "loi", "lỗi",
        "that vong", "thất vọng", "khieu nai", "khiếu nại", "phan nan", "phàn nàn",
        "khong ngon", "không ngon", "man qua", "mặn quá", "nhat", "nhạt",
        "khong ok", "không ok", "khong on", "không ổn", "khong duoc", "không được",
        "thieu", "thiếu", "giao sai", "giao nham", "giao nhầm", "nham mon", "nhầm món",
        "vo", "vỡ", "be", "bể", "hu", "hư", "hong", "hỏng", "nát", "nat",
        "tuc", "tức", "gian", "giận", "buc", "bực",
        "khong hai long", "không hài lòng", "k hài lòng", "k hai long", "ko hài lòng", "ko hai long", 
        "chả hài lòng", "cha hai long", "không thích", "khong thich", "k thích", "k thich", "ko thích", "ko thich",
        "đắt", "dat", "mắc", "mac", "giá cao", "gia cao", "chém", "chem",
        "thái độ", "thai do", "bất lịch sự", "bat lich su", "vô duyên", "vo duyen",
        "dơ", "bẩn", "ban", "có tóc", "co toc", "có sâu", "co sau", "mất vệ sinh", "mat ve sinh",
        "móp", "méo", "rách", "rach", "xấu", "xau", "cũ", "cu", "ố", "o",
        "hở keo", "ho keo", "bung keo", "xuoc", "xước", "trầy", "tray",
        # emoji
        "😡", "😤", "👎", "💢", "😞", "😠", "🤬", "😭", "😢", "😔", "😣", "🙄", "😒", "🤢", "🤮", "🤧", "🥲",
        # sai chính tả
        "teeee", "channn", "cham wa", "chậm wá", "ko ngon", "k ngon", "hem ngon",
        "loi roi", "lỗi rồi", "te qua", "tệ quá",
        "lua dao", "lừa đảo", "treo đầu dê", "treo dau de"
    ]
}

# Preprocess (normalize) keyword dictionaries
INTENT_KEYWORDS_N = preprocess_keywords(INTENT_KEYWORDS)
EMOTION_KEYWORDS_N = preprocess_keywords(EMOTION_KEYWORDS)

def classify_intent(text: str) -> str:
    """Phân loại intent của text (keyword-based)"""
    text_norm = normalize_text(text)

    # Thứ tự ưu tiên kiểm tra (có thể chỉnh theo nhu cầu)
    priority = [
        "phan_hoi_tieu_cuc", "phan_hoi_tich_cuc",
        "thong_tin_quan", "thong_tin_dich_vu",
        "thong_tin_phuong_thuc_thanh_toan", "thong_tin_mon_an",
        "dat_ban", "dat_mon_an", "yeu_cau_mon_an",
        "chao_hoi_chung",
    ]

    for label in priority:
        for kw in INTENT_KEYWORDS_N[label]:
            # emoji không normalize -> check trên text gốc
            if any(ch in kw for ch in ["😊", "😍", "❤", "👍", "🥰", "😡", "😤", "👎", "💢", "😞", "😠", "🤬", "😭", "😢", "🙏", "💖", "💕", "🤩", "😁", "😄", "😔", "😣"]):
                if kw in text:
                    return label
            else:
                if keyword_in_text(text_norm, kw):
                    return label

    return "khac"

def classify_emotion(text: str) -> str:
    """Phân loại emotion của text (keyword-based)"""
    text_norm = normalize_text(text)

    # Ưu tiên check tiêu cực trước để tránh trường hợp phủ định (không hài lòng)
    for emotion in ["tieu_cuc", "tich_cuc"]:
        for kw in EMOTION_KEYWORDS_N[emotion]:
            if any(ch in kw for ch in ["😊", "😍", "❤", "👍", "🥰", "😡", "😤", "👎", "💢", "😞", "😠", "🤬", "😭", "😢", "🙏", "💖", "💕", "🤩", "😁", "😄", "😔", "😣"]):
                if kw in text:
                    return emotion
            else:
                if keyword_in_text(text_norm, kw):
                    return emotion

    return "trung_lap"

def extract_texts(item) -> list:
    """Trích xuất text từ item"""
    texts = []

    if isinstance(item, dict):
        if "user_query" in item:
            if isinstance(item["user_query"], str):
                texts.append(item["user_query"])
            elif isinstance(item["user_query"], list):
                texts.extend([x for x in item["user_query"] if isinstance(x, str)])

        if "patterns" in item and isinstance(item["patterns"], list):
            texts.extend([x for x in item["patterns"] if isinstance(x, str)])

    elif isinstance(item, str):
        texts.append(item)

    return [t for t in texts if t and t.strip()]

def process_file(file_path: str) -> list:
    """Xử lý file JSON"""
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        data = [data]

    results = []
    for item in data:
        for text in extract_texts(item):
            results.append({
                "text": text,
                "intent": classify_intent(text),
                "emotion": classify_emotion(text),
            })

    return results

import pandas as pd

# ... (keyword matching functions remain the same) ...

def process_csv(file_path: str) -> list:
    """Xử lý file CSV (Kaggle dataset)"""
    results = []
    try:
        df = pd.read_csv(file_path, encoding='utf-8')
        if 'Review' in df.columns:
            for text in df['Review'].dropna().astype(str):
                text = text.strip()
                if text:
                    results.append({
                        "text": text,
                        "intent": classify_intent(text),
                        "emotion": classify_emotion(text),
                    })
    except Exception as e:
        print(f"Error reading CSV {file_path}: {e}")
    return results

def main():
    base_path = Path("d:/data_label")
    example_folder = base_path / "example"
    kaggle_folder = base_path / "kaggle"
    output_folder = base_path / "classified_output"

    output_folder.mkdir(exist_ok=True)

    intent_labels = [
        "thong_tin_mon_an", "thong_tin_quan", "thong_tin_dich_vu",
        "thong_tin_phuong_thuc_thanh_toan", "dat_mon_an", "dat_ban",
        "yeu_cau_mon_an", "phan_hoi_tich_cuc", "phan_hoi_tieu_cuc",
        "chao_hoi_chung", "khac"
    ]
    emotion_labels = ["tich_cuc", "tieu_cuc", "trung_lap"]

    all_data = []
    by_intent = {label: [] for label in intent_labels}
    by_emotion = {label: [] for label in emotion_labels}

    # 1. Process JSON files
    json_files = list(example_folder.glob("*.json"))
    print(f"📂 JSON Files: {len(json_files)}")
    
    for json_file in json_files:
        print(f"→ {json_file.name}", end=" ")
        try:
            results = process_file(str(json_file))
            for item in results:
                all_data.append(item)
                by_intent[item["intent"]].append(item)
                by_emotion[item["emotion"]].append(item)
            print(f"✓ {len(results)} items")
        except Exception as e:
            print(f"✗ {e}")

    # 2. Process Kaggle CSV files
    csv_files = ["train_data.csv", "test_data.csv", "val_data.csv"]
    print(f"\n📂 Kaggle CSV Files:")
    
    for csv_name in csv_files:
        csv_path = kaggle_folder / csv_name
        if csv_path.exists():
            print(f"→ {csv_name}", end=" ")
            try:
                results = process_csv(str(csv_path))
                for item in results:
                    all_data.append(item)
                    by_intent[item["intent"]].append(item)
                    by_emotion[item["emotion"]].append(item)
                print(f"✓ {len(results)} items")
            except Exception as e:
                print(f"✗ {e}")
        else:
            print(f"→ {csv_name} (Not found)")

    print("\n" + "=" * 50)
    print("💾 Lưu kết quả tổng hợp...")

    with open(output_folder / "data_classified.json", "w", encoding="utf-8") as f:
        json.dump(all_data, f, ensure_ascii=False, indent=2)

    print("\n📊 THỐNG KÊ INTENT")
    print("=" * 50)
    print(f"Tổng: {len(all_data)} items\n")

    for label in intent_labels:
        count = len(by_intent[label])
        pct = count / len(all_data) * 100 if all_data else 0
        bar = "█" * int(pct / 2)
        print(f"{label:35} {count:>6} ({pct:5.1f}%) {bar}")

    print("\n📊 THỐNG KÊ EMOTION")
    print("=" * 50)

    for label in emotion_labels:
        count = len(by_emotion[label])
        pct = count / len(all_data) * 100 if all_data else 0
        bar = "█" * int(pct / 2)
        print(f"{label:15} {count:>6} ({pct:5.1f}%) {bar}")

    print(f"\n✅ Đã lưu: {output_folder / 'data_classified.json'}")

if __name__ == "__main__":
    main()
