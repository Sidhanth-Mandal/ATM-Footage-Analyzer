import type { Language } from "../api/types";

export interface LocalizedQuote {
  tag: Record<Language, string>;
  quote: Record<Language, string>;
  author: Record<Language, string>;
  agenda: Record<Language, string>;
}

export const SECURITY_QUOTES: LocalizedQuote[] = [
  {
    tag: {
      en: "R4C · Agenda",
      hi: "R4C · एजेंडा",
      raj: "R4C · संकल्प",
    },
    quote: {
      en: "Innovate · Secure · Empower — Together for a Safer Digital Rajasthan.",
      hi: "नवाचार · सुरक्षा · सशक्तिकरण — सुरक्षित डिजिटल राजस्थान के लिए एकजुट प्रयास।",
      raj: "नवाचार · सुरक्षा · सशक्तिकरण — सुरक्षित डिजिटल राजस्थान वास्ते एकजुट प्रयास।",
    },
    author: {
      en: "R4C (Rajasthan Cyber Crime Control Centre)",
      hi: "R4C (राजस्थान साइबर क्राइम कंट्रोल सेंटर)",
      raj: "R4C (राजस्थान साइबर क्राइम कंट्रोल सेंटर)",
    },
    agenda: {
      en: "Strengthening cyber forensics, rapid financial fraud response (1930), and digital evidence precision.",
      hi: "साइबर फोरेंसिक, त्वरित वित्तीय धोखाधड़ी प्रतिक्रिया (1930) और डिजिटल साक्ष्य की सटीकता को सुदृढ़ करना।",
      raj: "साइबर फोरेंसिक, तुरंत साइबर ठगी मदद (1930) अर डिजिटल सबूत री सटीकता ने मजबूत बणाणो।",
    },
  },
  {
    tag: {
      en: "Rajasthan Police · Motto",
      hi: "राजस्थान पुलिस · ध्येय वाक्य",
      raj: "राजस्थान पुलिस · ध्येय वाक्य",
    },
    quote: {
      en: "सेवार्थ कटिबद्धता (Committed to Service) — Upholding forensic integrity and citizen trust in every investigation.",
      hi: "सेवार्थ कटिबद्धता — प्रत्येक जांच में फोरेंसिक अखंडता और नागरिकों के विश्वास को सर्वोपरि रखना।",
      raj: "सेवार्थ कटिबद्धता — हर जांच में सांच अर नागरिकां रे भरोसे ने सब सूं ऊपर राखणो।",
    },
    author: {
      en: "Rajasthan Police",
      hi: "राजस्थान पुलिस",
      raj: "राजस्थान पुलिस",
    },
    agenda: {
      en: "Technology-driven policing with human-verified leads, tamper-evident audit chains, and swift justice.",
      hi: "मानवीय सत्यापन, छेड़छाड़-रोधी ऑडिट श्रृंखला और त्वरित न्याय के साथ तकनीक-आधारित पुलिसिंग।",
      raj: "मिनख सूं पक्को सत्यापन, सुरक्षित ऑडिट कड़ी अर तेज न्याय रे साथै तकनीक-आधारित पुलिसिंग।",
    },
  },
  {
    tag: {
      en: "Cyber Security · Measure",
      hi: "साइबर सुरक्षा · सावधानी",
      raj: "साइबर सुरक्षा · बचाव",
    },
    quote: {
      en: "Shield the ATM keypad, inspect card slots for skimmers, and never share OTPs, PINs, or remote screen access.",
      hi: "ATM कीपैड को हाथ से ढकें, स्किमर के लिए कार्ड स्लॉट जांचें, और कभी भी OTP, PIN या स्क्रीन एक्सेस साझा न करें।",
      raj: "ATM पिन दबाते टाइम कीपैड ढक्यो राखो, स्किमर वास्ते कार्ड स्लॉट जाँचो अर OTP या PIN कदे नीं बताओ।",
    },
    author: {
      en: "Preventive Cyber Hygiene",
      hi: "निवारक साइबर स्वच्छता",
      raj: "साइबर सुरक्षा री सावधानी",
    },
    agenda: {
      en: "Report suspicious ATM or banking fraud immediately at cybercrime.gov.in or helpline 1930.",
      hi: "संदिग्ध ATM या बैंकिंग धोखाधड़ी की तुरंत cybercrime.gov.in या हेल्पलाइन 1930 पर रिपोर्ट करें।",
      raj: "किसी भी ATM या बैंक ठगी री शिकायत तुरंत cybercrime.gov.in या हेल्पलाइन 1930 माथै दर्ज कराओ।",
    },
  },
  {
    tag: {
      en: "Rajasthan Police · Resolve",
      hi: "राजस्थान पुलिस · संकल्प",
      raj: "राजस्थान पुलिस · संकल्प",
    },
    quote: {
      en: "सुरक्षा आपकी, संकल्प हमारा (Your Security is Our Resolve) — Vigilance today prevents cyber fraud tomorrow.",
      hi: "सुरक्षा आपकी, संकल्प हमारा — आज की सतर्कता कल के साइबर अपराध को रोकती है।",
      raj: "सुरक्षा आपकी, संकल्प हमारा — आज री सतर्कता काल रा साइबर अपराध ने रोके है।",
    },
    author: {
      en: "Rajasthan Police Cyber Wing",
      hi: "राजस्थान पुलिस साइबर विंग",
      raj: "राजस्थान पुलिस साइबर विंग",
    },
    agenda: {
      en: "Disrupting card-skimming syndicates, mule cash-out networks, and digital arrest scams across districts.",
      hi: "सभी जिलों में कार्ड-स्किमिंग गिरोहों, म्यूल कैश-आउट नेटवर्क और डिजिटल अरेस्ट घोटालों को ध्वस्त करना।",
      raj: "सगळां जिलां में कार्ड-स्किमिंग गिरोह, म्यूल नेटवर्क अर डिजिटल अरेस्ट ठगी ने जड़ सूं खत्म करणो।",
    },
  },
  {
    tag: {
      en: "Cyber Security · Quote",
      hi: "साइबर सुरक्षा · विचार",
      raj: "साइबर सुरक्षा · विचार",
    },
    quote: {
      en: "Cyber security is not a one-time setup — it is continuous vigilance, strong authentication, and accountable evidence.",
      hi: "साइबर सुरक्षा एक बार की व्यवस्था नहीं है — यह निरंतर सतर्कता, मजबूत प्रमाणीकरण और विश्वसनीय साक्ष्य की प्रक्रिया है।",
      raj: "साइबर सुरक्षा खाली एक बार रो काम कोनी — ओ लगातार सतर्कता, मजबूत पहचान अर पक्का सबूत रो सिलसिलो है।",
    },
    author: {
      en: "Cyber Defense Principle",
      hi: "साइबर रक्षा सिद्धांत",
      raj: "साइबर सुरक्षा सिद्धांत",
    },
    agenda: {
      en: "Preserve original CCTV hashes (SHA-256), align DVR clock offsets, and verify every suspect lead by eye.",
      hi: "मूल CCTV हैश (SHA-256) सुरक्षित रखें, DVR घड़ी अंतर मिलाएँ और प्रत्येक संदिग्ध सुराग की स्वयं पुष्टि करें।",
      raj: "असली CCTV हैश (SHA-256) संभाळ ने राखो, DVR घड़ी मिलाओ अर हर सुराग री खुद आँख सूं जांच करो।",
    },
  },
  {
    tag: {
      en: "R4C · Mission",
      hi: "R4C · मिशन",
      raj: "R4C · मिशन",
    },
    quote: {
      en: "Think · Build · Innovate — Turning hours of CCTV footage into verified, court-ready investigative leads.",
      hi: "सोचें · बनाएँ · नवाचार करें — घंटों की CCTV फुटेज को सत्यापित, न्यायालय-योग्य जांच सुरागों में बदलना।",
      raj: "सोचो · बणाओ · नवाचार करो — घंटां री CCTV फुटेज ने पक्का अर अदालत लायक सुराग में बदलणो।",
    },
    author: {
      en: "R4C Cyber Innovation Initiative",
      hi: "R4C साइबर नवाचार पहल",
      raj: "R4C साइबर नवाचार पहल",
    },
    agenda: {
      en: "Empowering cyber police stations with offline-capable, privacy-preserving forensic video analytics.",
      hi: "ऑफ़लाइन-सक्षम और गोपनीयता-सुरक्षित फोरेंसिक वीडियो एनालिटिक्स से साइबर पुलिस थानों को सशक्त बनाना।",
      raj: "ऑफ़लाइन अर सुरक्षित फोरेंसिक वीडियो एनालिटिक्स सूं साइबर पुलिस थाणां ने ताकतवर बणाणो।",
    },
  },
];
