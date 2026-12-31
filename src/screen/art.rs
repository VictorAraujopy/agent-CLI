//! The butterfly drawn in characters, in the three positions of a wing flap.
//!
//! The bits of the left wing of the open butterfly, read row by row, are the app name in ASCII. The right wing is the
//! left one mirrored.

pub const BUTTERFLY_OPEN: [&str; 10] = [
    r"            \   /            ",
    r"{011000}     \|/     {000110}",
    r"{0101100111}  |  {1110011010}",
    r"{011001010110}|{011010100110}",
    r"  {1110011101}|{1011100111}  ",
    r"    {00001011}|{11010000}    ",
    r"  {0101000011}|{1100001010}  ",
    r"  {01001100}  |  {00110010}  ",
    r"   {010010}       {010010}   ",
    r"     {01}           {10}     ",
];

pub const BUTTERFLY_HALF: [&str; 10] = [
    r"            \   /            ",
    r"   {0110}    \|/    {0110}   ",
    r"   {0001011}  |  {1101000}   ",
    r"   {001110110}|{011011100}   ",
    r"     {0101011}|{1101010}     ",
    r"      {011100}|{001110}      ",
    r"     {1110100}|{0010111}     ",
    r"     {001011} | {110100}     ",
    r"      {010}       {010}      ",
    r"       {1}         {1}       ",
];

pub const BUTTERFLY_FOLDED: [&str; 10] = [
    r"            \   /            ",
    r"     {011}   \|/   {110}     ",
    r"     {00001}  |  {10000}     ",
    r"     {0110011}|{1100110}     ",
    r"       {10110}|{01101}       ",
    r"        {0101}|{1010}        ",
    r"       {01101}|{10110}       ",
    r"       {1100} | {0011}       ",
    r"       {11}       {11}       ",
    r"       {1}         {1}       ",
];
